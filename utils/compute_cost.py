import argparse
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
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
import matplotlib.pyplot as plt
import seaborn as sns
import wandb
from torch.utils.data import DataLoader

# 1. Set Hyper-parameters  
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
    eval_steps=6000,   # 합리적이며 효율적
    logging_steps=500,
    save_steps = 2000,
    save_total_limit=3,
    seed=42,
    output_dir="./cost/medi",
    run_name="cost_medi_{algo}"
)

import time, json
from contextlib import suppress
from fvcore.nn import FlopCountAnalysis

class TrainingProfiler(TrainerCallback):
    def __init__(self, example_batch, log_flops=True, device="cuda", summary_path="train_cost_summary.json"):
        self.device = device
        self.example_batch = {k: v.to(device) for k, v in example_batch.items()}
        self.batch_tokens = self.example_batch["input_ids"].numel()
        self.log_flops  = log_flops
        self._flops     = None
        self.step_cnt   = 0
        self.time_sum   = 0.0      # sec
        self.tok_sum    = 0        # 총 토큰
        self.peak_mem_max = 0      # MB
        self.summary_path = summary_path

    # ──────────────────────────────────────────
    def on_step_begin(self, args, state, control, **kw):
        torch.cuda.reset_peak_memory_stats(self.device)
        self.t0 = time.perf_counter()

    def on_step_end(self, args, state, control, **kw):
        dt = time.perf_counter() - self.t0                   # sec/step
        peak = torch.cuda.max_memory_allocated(self.device) / 2**20

        self.step_cnt   += 1
        self.time_sum   += dt
        self.tok_sum    += self.batch_tokens
        self.peak_mem_max = max(self.peak_mem_max, peak)

        if self.log_flops and self._flops is None:
            pos = (self.example_batch["input_ids"],
                   self.example_batch["attention_mask"])
            if "token_type_ids" in self.example_batch:
                pos += (self.example_batch["token_type_ids"],)
            with suppress(Exception):
                self._flops = FlopCountAnalysis(kw["model"], pos).total() / 1e9

        wandb.log({
            "train/step_ms": dt*1000,
            "train/tok_per_sec": self.batch_tokens/dt,
            "train/peak_mem_MB": peak,
        }, step=state.global_step)

    # ──────────────────────────────────────────
    def on_train_end(self, args, state, control, **kw):
        avg_step_ms   = self.time_sum / self.step_cnt * 1000
        avg_tok_sec   = self.tok_sum  / self.time_sum
        summary = {
            "avg_step_ms"   : round(avg_step_ms, 2),
            "avg_tok_per_s" : round(avg_tok_sec, 2),
            "max_peak_mem_MB": round(self.peak_mem_max, 1),
            "flops_G"       : round(self._flops, 3) if self._flops else None,
            "total_steps"   : int(self.step_cnt),
            "total_time_h"  : round(self.time_sum/3600, 3),
        }

        # wandb summary 로 넣기 → 대시보드 ‘Run summary’ 에 바로 확인
        wandb.run.summary.update(summary)

        # 로컬 파일로 저장
        with open(self.summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        print("\n=== Training cost summary ===")
        for k,v in summary.items():
            print(f"{k:>17}: {v}")

# 2. Custom Self‑Attention Module  
class HighSelfAttention(nn.Module):
    def __init__(self, base_attn: nn.Module):
        super().__init__()
        # Keep the original attention sub‑module for Q,K,V & dense projection
        self.base_attn = base_attn
        self.gate_values = None   
    
    def update_attention_potts_vectorized(self, basic_attention, alpha=0.05):
        B, H, L, _ = basic_attention.shape  # 마지막 차원도 L
        
        exp_alpha = torch.exp(torch.tensor(alpha, device=basic_attention.device))
        sum_all = basic_attention.sum(dim=-1, keepdim=True)  # shape: [B, H, L, 1]
        messages = exp_alpha * sum_all + (1.0 - exp_alpha) * basic_attention  
        prod_all = torch.prod(messages, dim=2)
        message_product = prod_all.unsqueeze(2) / (messages + 1e-12)
        updated = basic_attention * message_product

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

class LowSelfAttention(nn.Module):
    def __init__(self, base_attn: nn.Module):
        super().__init__()
        # Keep the original attention sub‑module for Q,K,V & dense projection
        self.base_attn = base_attn
        self.gate_values = None   
    
    def update_attention_potts_vectorized(self, basic_attention, alpha=0.05):
        B, H, L, _ = basic_attention.shape  # 마지막 차원도 L
        
        exp_alpha = torch.exp(-torch.tensor(alpha, device=basic_attention.device))
        sum_all = basic_attention.sum(dim=-1, keepdim=True)  # shape: [B, H, L, 1]
        messages = exp_alpha * sum_all + (1.0 - exp_alpha) * basic_attention  
        prod_all = torch.prod(messages, dim=2)
        message_product = prod_all.unsqueeze(2) / (messages + 1e-12)
        updated = basic_attention * message_product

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

class NormSelfAttention(nn.Module):
    def __init__(self, base_attn: nn.Module):
        super().__init__()
        # Keep the original attention sub‑module for Q,K,V & dense projection
        self.base_attn = base_attn
        self.gate_values = None   
    
    def update_attentions(
        self,
        attention_probs: torch.Tensor,
    ) -> torch.Tensor:
       
        B, H, L, _ = attention_probs.shape 
        AAT = torch.matmul(attention_probs, attention_probs.transpose(-2, -1)) # [B, H, L, L]
        AAT_norm = F.normalize(AAT, p=1, dim=-1)
        eps = 1e-12
        attention_probs_clamped = torch.clamp(attention_probs, min=eps)
        AAT_norm_clamped = torch.clamp(AAT_norm, min=eps)
        logA = attention_probs_clamped.log()
        logB = AAT_norm_clamped.log()
        update_attn = F.softmax(logA + logB, dim=-1)
        return update_attn, AAT_norm_clamped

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
        # probs = self.refine_attention(probs)
        B, H, L, L = probs.shape
        attention_probs_new, mess = self.update_attentions(probs)

        self.gate_values  = {
            'messages': mess.detach(),
            'new_attn_probs': attention_probs_new.detach(),
            'original_attention_probs': probs.detach()
        }

        probs = self.base_attn.dropout(attention_probs_new)

        # 6. Context = Σ  probs · V
        context = torch.matmul(probs, v)  # (B, H, L, d)
        context = context.permute(0, 2, 1, 3).contiguous()
        new_shape = context.size()[:-2] + (self.base_attn.all_head_size,)
        context = context.view(new_shape)

        if output_attentions:
            return (context, probs)
        return (context,)

# 3. Model Assembly Helper  
def build_custom_bert(block_size: int, algo: str) -> BertForMaskedLM:
    """Create a small BERT‑style encoder with our custom attention"""
    bert_cfg = BertConfig(
        vocab_size=30522,
        hidden_size=512,
        num_hidden_layers=8,
        num_attention_heads=8,
        intermediate_size=2048,
        max_position_embeddings=block_size + 2,
    )
    model = BertForMaskedLM(bert_cfg)
    # Swap every layer's self‑attention with CustomSelfAttention
    if algo =="norm":
        for layer in model.bert.encoder.layer:
            layer.attention.self = NormSelfAttention(layer.attention.self)
    elif algo =="high":
        for layer in model.bert.encoder.layer:
            layer.attention.self = HighSelfAttention(layer.attention.self)
    elif algo=="low":
        for layer in model.bert.encoder.layer:
            layer.attention.self = LowSelfAttention(layer.attention.self)
    else:
        print(model)
        return model
    print(model)
    return model

# 4. Dataset Loader (multi‑corpus)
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

# 5. Training & Evaluation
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

# 6. Compute cost Measure  
def compute_cost(args):
    print(f"[Cost-run] measuring for {args.cost_steps} steps…")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
    ds = load_and_tokenize(parse_pairs(args.dataset), tokenizer, args.block_size, args.seed)
    keep = args.cost_steps * args.per_device_train_batch_size
    ds["train"] = ds["train"].shuffle(seed=args.seed).select(range(keep))

    model = build_custom_bert(args.block_size, args.algo)
    collator = DataCollatorForLanguageModeling(tokenizer, 0.15)
    device   = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    sample_batch = next(iter(DataLoader(ds["train"], batch_size=1, collate_fn=collator)))
    profiler = TrainingProfiler(example_batch=sample_batch,log_flops=True,device=device,
                                summary_path=os.path.join(args.output_dir, "cost_summary.json"))

    targs = TrainingArguments(
        output_dir         = os.path.join(args.output_dir, "cost_run"),
        run_name           = (args.run_name).format(algo=args.algo),
        report_to          = ["wandb"],
        max_steps          = args.cost_steps,
        per_device_train_batch_size = args.per_device_train_batch_size,
        learning_rate      = args.learning_rate,
        lr_scheduler_type  = args.lr_scheduler_type,
        weight_decay       = args.weight_decay,
        warmup_steps       = 0,
        logging_steps      = 1,
        evaluation_strategy= "no",
        save_strategy      = "no",
        disable_tqdm       = True,
        bf16               = True,
        seed               = args.seed,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds["train"],
        data_collator=collator,
        callbacks=[profiler],
    )

    wandb.init(project="rebuttal", name=args.run_name+"_COST")
    trainer.train()
    wandb.finish()

    with open(os.path.join(args.output_dir, "cost_summary.json")) as f:
        summary = json.load(f)

    print("\n======= COST SUMMARY (dry-run) =======")
    for k, v in summary.items():
        print(f"{k:>18}: {v}")
    print("======================================")


# 7. Running (Entrypoint)
def get_cli():
    p = argparse.ArgumentParser(description="Tiny‑LM full‑train on multi‑corpus")
    for key, val in DEFAULT_HPARAMS.items():
        arg_type = type(val) if val is not None else str
        p.add_argument(f"--{key}", default=val, type=arg_type)

    p.add_argument("--cost",       action="store_true",
                   help="Run short profiling only, do NOT full-train.")
    p.add_argument("--cost_steps", type=int, default=200,
                   help="Number of training steps for cost profiling.")
    p.add_argument("--algo", type=str, default=None)
    p.add_argument("--do_train", action="store_true")
    return p.parse_args()

if __name__ == "__main__":
    args = get_cli()
    if args.cost:
        compute_cost(args)
    else:
        run_training(args)
