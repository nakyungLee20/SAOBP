from __future__ import annotations
import math, argparse, wandb, torch
from dataclasses import dataclass
from typing import List, Dict
from datasets import load_dataset, DatasetDict, concatenate_datasets
from transformers import (
    AutoTokenizer,
    GPT2Config, GPT2LMHeadModel,
    TrainingArguments, Trainer,
    DataCollatorForLanguageModeling,
)
import torch.nn as nn

DEFAULT_HPARAMS = dict(
    dataset="wikitext wikitext-2-raw-v1 bookcorpus plain_text",
    block_size=128,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=32,
    max_steps=60000,
    learning_rate=5e-4,
    lr_scheduler_type="cosine",
    weight_decay=0.01,
    warmup_steps=3000,
    eval_steps=5000,
    logging_steps=500,
    save_steps=3000,
    save_total_limit=2,
    seed=42,
    output_dir=".checkpoints/decoder/mini/high_mini",
    run_name="high_gpt_mini",
)

class CustomCausalSelfAttention(nn.Module):
    """Drop‑in replacement for GPT‑2 Attention using Potts refinement."""
    def __init__(self, orig_attn: nn.Module, alpha: float = 0.2):
        super().__init__()
        self.qkv_proj = orig_attn.c_attn      # shared QKV projection
        self.out_proj = orig_attn.c_proj
        self.num_heads = orig_attn.num_heads
        self.head_dim = orig_attn.head_dim
        self.alpha = alpha
        self.scale = self.head_dim ** -0.5
    
    def update_attention_potts_causal(self, attn_scores: torch.Tensor, # (B, H, T_q, T_k)
        causal_mask: torch.Tensor,           # bool, True for j ≤ i
        alpha: float = 0.2, eps: float = 1e-12):
        masked_scores = attn_scores.masked_fill(~causal_mask, -1e4)
        P = torch.softmax(masked_scores, dim=-1)                     # (B,H,T,Tk)

        exp_alpha = math.e ** alpha
        sum_all   = (P * causal_mask).sum(dim=-1, keepdim=True)      # ∑_j P_ij
        messages  = exp_alpha * sum_all + (1.0 - exp_alpha) * P      # (B,H,T,Tk)
        messages  = torch.where(causal_mask, messages.clamp_min(eps), torch.ones_like(messages))    # off-diag 1.0

        log_m = messages.log()
        log_prod_all = log_m.sum(dim=2, keepdim=True)                # Σ_j' log m
        log_msg_prod = log_prod_all - log_m                          # leave-one-out
        log_msg_prod = log_msg_prod - log_msg_prod.max(dim=-1, keepdim=True).values

        logP = (P + eps).log()
        updated = torch.softmax(logP + log_msg_prod, dim=-1) * causal_mask
        updated = updated / (updated.sum(dim=-1, keepdim=True) + eps)
        return updated

    def forward(self,
        hidden_states: torch.Tensor,
        layer_past: tuple | None = None,
        attention_mask: torch.Tensor | None = None,
        head_mask: torch.Tensor | None = None,    
        use_cache: bool = False,
        output_attentions: bool = False,
    ):
        B, T, C = hidden_states.size()

        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # Cache mechanism -------------------------------------------
        if layer_past is not None:
            past_k, past_v = layer_past  # (B, H, Tp, D)
            k = torch.cat([past_k, k], dim=-2)
            v = torch.cat([past_v, v], dim=-2)
        present = (k, v) if use_cache else None

        # Scaled dot‑product + Potts refinement ----------------------
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale           # (B,H,T,T_k)
        causal = torch.tril(torch.ones(T, k.size(-2), dtype=torch.bool, device=q.device))
        causal = causal.view(1, 1, T, k.size(-2))  # broadcast
        if attention_mask is not None:
            causal = causal & attention_mask.bool()  # combine masks if provided
        attn_probs = self.update_attention_potts_causal(attn_scores, causal, self.alpha)

        if head_mask is not None:
            attn_probs = attn_probs * head_mask

        context = torch.matmul(attn_probs, v)  # (B,H,T,D)
        context = context.transpose(1, 2).contiguous().view(B, T, C)
        attn_output = self.out_proj(context)

        # Return HF‑style tuple
        outputs = (attn_output,)
        if use_cache:
            outputs += (present,)
        if output_attentions:
            outputs += (attn_probs,)
        return outputs
 

SCALE2CFG = {
    "mini":   dict(d_model=192, n_layers=4, n_heads=4),   # ~11 M params
    "small":  dict(d_model=256, n_layers=6, n_heads=4),   # ~28 M params
    "medium": dict(d_model=512, n_layers=8, n_heads=8),   # ~51 M params  (≈ 50‑range)
}

def build_custom_gpt(block_size: int, scale: str = "mini") -> GPT2LMHeadModel:
    cfg_kwargs = SCALE2CFG[scale]
    cfg = GPT2Config(
        n_positions=block_size,
        n_ctx=block_size,
        n_embd=cfg_kwargs["d_model"],
        n_layer=cfg_kwargs["n_layers"],
        n_head=cfg_kwargs["n_heads"],
        bos_token_id=50256,
        eos_token_id=50256,
        vocab_size=50257,
    )
    model = GPT2LMHeadModel(cfg)
    for block in model.transformer.h:
        block.attn = CustomCausalSelfAttention(block.attn)  # swap in‑place
    print(model)
    return model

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

def run_training(args):
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    ds = load_and_tokenize(parse_pairs(args.dataset), tokenizer, args.block_size, args.seed)
    model = build_custom_gpt(args.block_size, args.model_scale)
    collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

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
        fp16=False,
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

# =========================================
# 5. CLI
# =========================================
def get_cli():
    p = argparse.ArgumentParser(description="GPT‑like tiny LM full‑training")
    for k, v in DEFAULT_HPARAMS.items():
        arg_type = type(v) if v is not None else str
        p.add_argument(f"--{k}", default=v, type=arg_type)
    p.add_argument("--do_train", action="store_true")
    return p.parse_args()

if __name__ == "__main__":
    cli_args = get_cli()
    if cli_args.do_train:
        run_training(cli_args)