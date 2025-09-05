import argparse
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset, DatasetDict, concatenate_datasets
from transformers import (
    AutoTokenizer,
    BertConfig,
    BertForMaskedLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    TrainerCallback,
    logging as hf_logging,
)
import wandb
from torch.utils.data import DataLoader

# ===============================
# 1. Set Hyper-parameters  
# ===============================
DEFAULT_HPARAMS = dict(
    model_name_or_path="",
    tokenizer_name="bert-base-uncased",
    dataset="wikitext wikitext-2-raw-v1 bookcorpus plain_text",
    block_size=128,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=32,
    max_steps=60000,
    learning_rate=5e-4,
    lr_scheduler_type="cosine",
    weight_decay=0.01,
    warmup_steps=3000,
    eval_steps=6000,  
    logging_steps=500,
    save_steps = 2000,
    save_total_limit=3,
    seed=42,
    output_dir="./cost/mini_high",
    run_name="cost_mini_high"
)

# profile_training.py
import time
from transformers import TrainerCallback
from fvcore.nn import FlopCountAnalysis
from contextlib import suppress

class TrainingProfiler(TrainerCallback):
    """
    * step_ms      : 1 step(= fwd+bwd+opt) 벽시계 시간 [ms]
    * tok_per_sec  : 초당 처리 토큰수
    * peak_mem_MB  : step 구간 최대 GPU 메모리 [MB]
    * flops_G      : 1-forward FLOPs [옵션]
    """
    def __init__(self, example_batch, log_flops=True, device="cuda"):
        # self.example_batch = {k: v[:1].to(device) for k, v in example_batch.items()}
        self.example_batch = {k: v.to(device) for k, v in example_batch.items()}
        self.batch_tokens = self.example_batch["input_ids"].numel()
        self.device = device
        self.log_flops = log_flops
        self._flops = None   # 첫 step에서 계산

    # ──────────────────────────────────────────────────────
    def on_step_begin(self, args, state, control, **kwargs):
        torch.cuda.reset_peak_memory_stats(self.device)
        self.t0 = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        dt = (time.perf_counter() - self.t0)          # [sec / step]
        step_ms = dt * 1000

        # batch = kwargs["inputs"]                      # ← Trainer 가 넘겨줌
        # tokens = batch["input_ids"].numel()           # batch × seq_len
        # tok_per_sec = tokens / dt
        tok_per_sec = self.batch_tokens / dt
        peak_mem = torch.cuda.max_memory_allocated(self.device) / 2**20  # MB

        # FLOPs (첫 step에서만 계산) ───────────────────────────
        if self.log_flops and self._flops is None:
            pos_args = (self.example_batch["input_ids"],
                        self.example_batch["attention_mask"])
            if "token_type_ids" in self.example_batch:
                pos_args += (self.example_batch["token_type_ids"],)
            with suppress(Exception):
                self._flops = FlopCountAnalysis(kwargs["model"], pos_args)\
                                   .total() / 1e9  # GFLOPs

        wandb.log({
            "train/step_ms"     : step_ms,
            "train/tok_per_sec" : tok_per_sec,
            "train/peak_mem_MB" : peak_mem,
            **({"train/flops_G": self._flops} if self._flops else {})
        }, step=state.global_step)

# ===============================
# 2. Custom Self‑Attention Module  
# ===============================
class CustomSelfAttention(nn.Module):
    def __init__(self, base_attn: nn.Module):
        super().__init__()
        # Keep the original attention sub‑module for Q,K,V & dense projection
        self.base_attn = base_attn
        self.gate_values = None   
    
    def update_attention_potts_vectorized(self, basic_attention, alpha=0.2):
        B, H, L, _ = basic_attention.shape  # 마지막 차원도 L
        
        # Precompute exp_alpha & row sum for each node (j)
        exp_alpha = torch.exp(torch.tensor(alpha, device=basic_attention.device))
        sum_all = basic_attention.sum(dim=-1, keepdim=True)  # shape: [B, H, L, 1]
        
        # Calculate messages on each node j (shape: [B, H, L, L])
        messages = exp_alpha * sum_all + (1.0 - exp_alpha) * basic_attention  
        
        # prod_all messages: each (B,H) with label k, shape: [B, H, L]
        prod_all = torch.prod(messages, dim=2)
        
        # Calculate message product excluding self-message m_i(k)
        # message_product[b, h, i, k] = prod_all[b, h, k] / messages[b, h, i, k]
        message_product = prod_all.unsqueeze(2) / (messages + 1e-12)
        
        # Each target node i's prior: basic_attention's i-th row (overall label distribution), shape: [B, H, L, L]
        # Both tensors have shape [B, H, L, L], allowing for correct elementwise multiplication
        updated = basic_attention * message_product
        
        # row-wise normalization (each target i's label distribution sum to 1)
        updated_sum = updated.sum(dim=-1, keepdim=True)
        updated_sum = torch.clamp(updated_sum, min=1e-12)
        normalized = updated / updated_sum
        
        return normalized

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor = None,
        head_mask: torch.Tensor = None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        past_key_value=None,
        output_attentions=False,
    ):
        # 1. Linear projections
        q = self.base_attn.query(hidden_states)
        k = self.base_attn.key(hidden_states)
        v = self.base_attn.value(hidden_states)

        # 2. Reshape: (B, L, H*d) → (B, H, L, d)
        q = self.base_attn.transpose_for_scores(q)
        k = self.base_attn.transpose_for_scores(k)
        v = self.base_attn.transpose_for_scores(v)

        # 3. Scaled dot‑product scores
        scores = torch.matmul(q, k.transpose(-1, -2))
        scores = scores / math.sqrt(self.base_attn.attention_head_size)
        if attention_mask is not None:
            scores = scores + attention_mask  # broadcasting mask

        # 4. Softmax
        probs = torch.nn.functional.softmax(scores, dim=-1)
        if head_mask is not None:
            probs = probs * head_mask

        # 5. ***Custom refinement BEFORE V‑multiplication***
        B, H, L, L = probs.shape
        self.gate_values  = {'original_attention_probs': probs.detach()}

        probs = self.update_attention_potts_vectorized(probs)
        self.gate_values["updates"]  = probs.detach() 
        probs = self.base_attn.dropout(probs)

        # 6. Context = Σ  probs · V
        context = torch.matmul(probs, v)  # (B, H, L, d)
        context = context.permute(0, 2, 1, 3).contiguous()
        new_shape = context.size()[:-2] + (self.base_attn.all_head_size,)
        context = context.view(new_shape)

        if output_attentions:
            return (context, probs)
        return (context,)

# ==========================
# 3. Model Assembly Helper  
# ==========================
def build_custom_bert(block_size: int) -> BertForMaskedLM:
    """Create a small BERT‑style encoder with our custom attention"""
    bert_cfg = BertConfig(
        vocab_size=30522,
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=1024,
        max_position_embeddings=block_size + 2,
    )
    model = BertForMaskedLM(bert_cfg)
    # Swap every layer's self‑attention with CustomSelfAttention
    for layer in model.bert.encoder.layer:
        layer.attention.self = CustomSelfAttention(layer.attention.self)
    return model

# ===============================
# 4. Dataset Loader (multi‑corpus)
# ===============================
@dataclass
class Pair:
    name: str
    config: str

def parse_pairs(s:str)->List[Pair]:
    t=s.split(); assert len(t)%2==0, "dataset string must be name/config pairs"
    return [Pair(t[i], t[i+1]) for i in range(0,len(t),2)]

def subsample(ds, frac: float, seed: int):
    if frac >= 1.0: return ds
    n = int(frac * len(ds))
    return ds.shuffle(seed=seed).select(range(n))

def load_and_tokenize(pairs:List[Pair], tok, blk:int, seed: int, nproc:int=4)->DatasetDict:
    buckets:Dict[str,List]=dict(train=[], validation=[])
    for p in pairs:
        raw=load_dataset(p.name, p.config)
        # 20 % subsample for BookCorpus large split
        if p.name == "bookcorpus":
            raw["train"] = subsample(raw["train"], 0.25, seed)
        if "validation" not in raw:
            raw = raw["train"].train_test_split(0.05, seed=seed); raw["validation"] = raw.pop("test")
        # --- tokenise (keep ONLY input_ids) ---
        def tok_fn(ex):
            return {"input_ids": tok(ex["text"], add_special_tokens=False)["input_ids"]}
        tok_ds=raw.map(tok_fn, batched=True, remove_columns=raw["train"].column_names, num_proc=nproc)
        # --- chunk to fixed length ---
        def chunk(ex):
            seq=sum(ex["input_ids"], [])
            L=len(seq)//blk*blk
            return {"input_ids":[seq[i:i+blk] for i in range(0,L,blk)]}
        tok_ds=tok_ds.map(chunk, batched=True, num_proc=nproc)
        for split in buckets: buckets[split].append(tok_ds[split])
    merged={s: concatenate_datasets(lst) for s,lst in buckets.items()}
    return DatasetDict(merged)

# ===============================
# 5. Training & Evaluation
# ===============================
def run_training(args):
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
    ds = load_and_tokenize(parse_pairs(args.dataset), tokenizer, args.block_size, args.seed)
    model = build_custom_bert(args.block_size)
    collator = DataCollatorForLanguageModeling(tokenizer, 0.15)

    if args.cost:
        sample_batch = next(iter(DataLoader(ds["train"], batch_size=1, shuffle=False, collate_fn=collator)))
        profiler = TrainingProfiler(sample_batch, log_flops=True)

    targs = TrainingArguments(
        output_dir=args.output_dir,
        report_to=["wandb"],
        run_name=args.run_name,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler_type,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        fp16=False,    # 끄고
        bf16=True, 
        evaluation_strategy="steps",
        eval_steps=args.eval_steps,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        data_collator=collator,
        callbacks=[profiler], 
    )
    torch.cuda.empty_cache()
    trainer.train()
    
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    wandb.finish()

# ==================================
# 6. Running (Entrypoint)
# ==================================
def get_cli():
    p = argparse.ArgumentParser(description="Tiny‑LM full‑train on multi‑corpus")

    # Add all default hyper‑parameters as CLI flags
    for key, val in DEFAULT_HPARAMS.items():
        arg_type = type(val) if val is not None else str
        p.add_argument(f"--{key}", default=val, type=arg_type)

    p.add_argument("--cost", action="store_true")
    p.add_argument("--do_train", action="store_true")
    p.add_argument("--sample_text", default="Paris is the capital of [MASK].")
    return p.parse_args()

if __name__ == "__main__":
    args = get_cli()
    if args.do_train:
        run_training(args)
