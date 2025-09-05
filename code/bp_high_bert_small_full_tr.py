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
    max_steps=150000,
    learning_rate=3e-4,
    lr_scheduler_type="cosine",
    weight_decay=0.03,
    warmup_steps=7500,
    eval_steps=6000,   # 합리적이며 효율적
    logging_steps=1000,
    save_steps = 3000,
    save_total_limit=2,
    seed=42,
    output_dir="./checkpoints/bp_high_smallbert",
    run_name="bp_high_smallbert"
)

# ===============================
# 2. Custom Self‑Attention Module  
# ===============================
class CustomSelfAttention(nn.Module):
    def __init__(self, base_attn: nn.Module):
        super().__init__()
        # Keep the original attention sub‑module for Q,K,V & dense projection
        self.base_attn = base_attn
        self.gate_values = None   
    
    def update_attention_potts_vectorized(self, basic_attention, alpha=0.08):
        B, H, L, _ = basic_attention.shape  # 마지막 차원도 L

        exp_alpha = torch.exp(torch.tensor(alpha, device=basic_attention.device))
        sum_all = basic_attention.sum(dim=-1, keepdim=True)  # shape: [B, H, L, 1]
        messages = exp_alpha * sum_all + (1.0 - exp_alpha) * basic_attention  
        prod_all = torch.prod(messages, dim=2)
        message_product = prod_all.unsqueeze(2) / (messages + 1e-12)
        updated = basic_attention * message_product
        
        # row-wise normalization (각 target i에 대해 라벨 분포 합 1)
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
        hidden_size=512,
        num_hidden_layers=4,
        num_attention_heads=8,
        intermediate_size=2048,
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
            raw["train"] = subsample(raw["train"], 0.6, seed)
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
    )
    torch.cuda.empty_cache()
    trainer.train()
    
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    wandb.finish()

# ==================================
# 6. Quick Inference & PPL Measure  
# ==================================
def masked_inference(model_dir: str, text: str):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = BertForMaskedLM.from_pretrained(model_dir)
    model.eval()

    # Insert [MASK] if not provided
    if "[MASK]" not in text:
        text = text.replace("<mask>", "[MASK]")
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits
    mask_idx = (inputs.input_ids == tokenizer.mask_token_id).nonzero(as_tuple=True)[1]
    top_tok = torch.topk(logits[0, mask_idx], k=5, dim=-1).indices.squeeze(0)
    predictions = tokenizer.batch_decode(top_tok)
    print("Top‑5 predictions for MASK:", predictions)


# ==================================
# 7. Running (Entrypoint)
# ==================================
def get_cli():
    p = argparse.ArgumentParser(description="Tiny‑LM full‑train on multi‑corpus")

    # Add all default hyper‑parameters as CLI flags
    for key, val in DEFAULT_HPARAMS.items():
        arg_type = type(val) if val is not None else str
        p.add_argument(f"--{key}", default=val, type=arg_type)

    p.add_argument("--do_train", action="store_true")
    p.add_argument("--do_infer", action="store_true")
    p.add_argument("--sample_text", default="Paris is the capital of [MASK].")
    return p.parse_args()

if __name__ == "__main__":
    args = get_cli()
    if args.do_train:
        run_training(args)
    if args.do_infer:
        masked_inference(args.output_dir, args.sample_text)
