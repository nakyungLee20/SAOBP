from pathlib import Path
from typing import List, Tuple, Literal, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForMultipleChoice,
    AutoModelForCausalLM,
)
from scipy.stats import pearsonr
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

###############################################################################
# 0. COMMON HELPERS ───────────────────────────────────────────────────────────
###############################################################################
@torch.no_grad()
def _softmax_if_needed(attn: torch.Tensor) -> torch.Tensor:  # [..., T, T]
    """Make sure the last dim is a probability distribution."""
    return F.softmax(attn, dim=-1) if attn.max() > 1 else attn

@torch.no_grad()
def compute_single_gtd(attn: torch.Tensor, *, beta: float = 0.9, K: int = 4,
                       p_norm: Literal["l1", "l2"] = "l2", eps: float = 1e-12) -> torch.Tensor:
    """GTD re‑using the **same** attention (layer‑wise or head‑wise)."""
    P = _softmax_if_needed(attn)
    G, P_t = torch.zeros_like(P), P.clone()
    for t in range(2, K + 1):
        P_t = P_t @ P
        G += (beta ** (t - 1)) * P_t

    if p_norm == "l1":
        direct, indirect = P.sum((-1, -2)), G.sum((-1, -2))
    else:
        direct, indirect = (P ** 2).sum((-1, -2)), (G ** 2).sum((-1, -2))
    return indirect / (direct + indirect + eps)  # (...,)

@torch.no_grad()
def compute_cross_layer_gtd(attn_stack: torch.Tensor, *, beta: float = 0.9,
                            K: int = 4, p_norm: str = "l2", eps: float = 1e-12) -> torch.Tensor:
    """Cross‑layer GTD – multiply **different** layers successively."""
    *lead, L, H, T, _ = attn_stack.shape
    P_layers = _softmax_if_needed(attn_stack)
    direct_all, indirect_all = [], []

    for start in range(L):
        prod = P_layers[..., start, :, :, :]  # [..., H, T, T]
        direct_term = (prod ** 2).sum((-1, -2)) if p_norm == "l2" else prod.sum((-1, -2))
        indirect_term = torch.zeros_like(direct_term)
        for step in range(2, min(K, L - start) + 1):
            prod = P_layers[..., start + step - 1, :, :, :] @ prod
            coeff = beta ** (step - 1)
            if p_norm == "l1":
                indirect_term += coeff * prod.sum((-1, -2))
            else:
                indirect_term += coeff * (prod ** 2).sum((-1, -2))
        direct_all.append(direct_term)
        indirect_all.append(indirect_term)

    direct = torch.stack(direct_all).mean(0)
    indirect = torch.stack(indirect_all).mean(0)
    return indirect / (direct + indirect + eps)  # lead dims + H

###############################################################################
# 1. TASK‑SPECIFIC EVALUATION + GTD IN ONE PASS
###############################################################################
class EvalResult:
    def __init__(self):
        self.correct = 0
        self.total = 0
        self.gtd_single_sum = 0.0
        self.gtd_cross_sum = 0.0
        self.n_gtd = 0

    def add_performance(self, preds: torch.Tensor, labels: torch.Tensor):
        self.correct += (preds == labels).sum().item()
        self.total += labels.numel()

    def add_gtd(self, attn: torch.Tensor):  # attn: [L,B,H,T,T] or [L,H,T,T]
        if attn.ndim == 5:
            attn = attn.permute(1, 0, 2, 3, 4)  # [B,L,H,T,T]
        # single‑layer GTD
        gtd_s = compute_single_gtd(attn).mean().item()
        # cross‑layer GTD
        gtd_c = compute_cross_layer_gtd(attn).mean().item()
        self.gtd_single_sum += gtd_s
        self.gtd_cross_sum += gtd_c
        self.n_gtd += 1

    @property
    def acc(self) -> float:
        return self.correct / self.total if self.total else 0.0

    @property
    def gtd_single(self) -> float:
        return self.gtd_single_sum / self.n_gtd if self.n_gtd else 0.0

    @property
    def gtd_cross(self) -> float:
        return self.gtd_cross_sum / self.n_gtd if self.n_gtd else 0.0

###############################################################################
# 2. DATA HELPERS
###############################################################################

DATASET_LOADERS = {
    "sst2": lambda split="validation": load_dataset("glue", "sst2", split=split),
    "hellaswag": lambda split="validation": load_dataset("hellaswag", split=split),
    "race": lambda split="validation": load_dataset("race", "middle", split=split),
    "wikitext": lambda split="validation": load_dataset("wikitext", "wikitext-103-v1", split=split),
}

###############################################################################
# 3. MAIN EVALUATION LOOP PER CHECKPOINT
###############################################################################
def evaluate_checkpoint(
    ckpt: str,
    task: str,
    *,
    sample_size: Optional[int] = 200,
    device: str = "cuda",
) -> Tuple[float, float, float]:
    """Return (performance, single‑GTD, cross‑GTD) for a single checkpoint.
    * For classification / multiple‑choice tasks → performance = accuracy.
    * For WikiText LM → performance = -perplexity (bigger is better for corr).
    """
    task = task.lower()
    tokenizer = AutoTokenizer.from_pretrained("/checkpoints/mini/ori_gtd_ppl")

    # ── 1. Model selection ─────────────────────────────────────────────────
    if task == "sst2":
        model = AutoModelForSequenceClassification.from_pretrained(ckpt).to(device)
    elif task in ("hellaswag", "race"):
        model = AutoModelForMultipleChoice.from_pretrained(ckpt).to(device)
    elif task == "wikitext":
        model = AutoModelForCausalLM.from_pretrained(ckpt).to(device)
    else:
        raise ValueError(f"Unsupported task {task}")
    model.eval()

    # ── 2. Dataset subset ──────────────────────────────────────────────────
    ds = DATASET_LOADERS[task]()
    if sample_size and len(ds) > sample_size:
        ds = ds.shuffle(seed=42).select(range(sample_size))

    def simple_collate(batch):
        keys = batch[0].keys()
        return {k: [item[k] for item in batch] for k in keys}

    # ============================
    #   A) Language‑model task
    # ============================
    if task == "wikitext":
        loader = DataLoader(ds, batch_size=4, collate_fn=simple_collate)
        total_loss, total_tokens = 0.0, 0
        gtd_single_sum, gtd_cross_sum, n_batches = 0.0, 0.0, 0
        for batch in loader:
            enc = tokenizer(
                batch["text"],
                truncation=True,
                padding=True,
                max_length=model.config.max_position_embeddings,
                return_tensors="pt",
            ).to(device)
            labels = enc["input_ids"].clone()
            out = model(**enc, labels=labels, output_attentions=True)
            loss = out.loss
            seq_tokens = labels.numel()
            total_loss += loss.item() * seq_tokens
            total_tokens += seq_tokens
            attn = torch.stack(out.attentions)  # [L,B,H,T,T]
            attn_b = attn.permute(1, 0, 2, 3, 4).cpu()
            gtd_single_sum += compute_single_gtd(attn_b).mean().item()
            gtd_cross_sum += compute_cross_layer_gtd(attn_b).mean().item()
            n_batches += 1

        ppl = np.exp(total_loss / total_tokens)
        performance = ppl  # higher is better (negated perplexity)
        gtd_single = gtd_single_sum / n_batches
        gtd_cross = gtd_cross_sum / n_batches

    # ============================
    #   B) Classification / MC
    # ============================
    else:
        loader = DataLoader(ds, batch_size=8, collate_fn=simple_collate)
        res = EvalResult()

        for batch in loader:
            if task == "sst2":
                # Raw sentences → tokenise here (do NOT rely on external collator).
                sentences = batch["sentence"]
                enc = tokenizer(sentences, padding=True, truncation=True, return_tensors="pt").to(device)
                labels = torch.tensor(batch["label"], dtype=torch.long).to(device)
                out = model(**enc, labels=labels, output_attentions=True)
                preds = out.logits.argmax(-1)
                res.add_performance(preds.cpu(), labels.cpu())
                res.add_gtd(torch.stack(out.attentions).cpu())

            else:  # HellaSwag / RACE (multiple‑choice)
                num_choices = len(batch["endings"][0]) if "endings" in batch else len(batch["options"][0])
                pair_a, pair_b = [], []
                batch_len = len(batch["label"] if task == "hellaswag" else batch["answer"])
                for i in range(batch_len):
                    if task == "hellaswag":
                        ctx = batch["ctx_a"][i] + " " + batch["ctx_b"][i]
                        opts = batch["endings"][i]
                        pair_a.extend([ctx] * num_choices)
                        pair_b.extend(opts)
                    else:  # RACE
                        passage = batch["article"][i]
                        q = batch["question"][i]
                        opts = batch["options"][i]
                        pair_a.extend([passage] * num_choices)
                        pair_b.extend([q + " " + o for o in opts])
                # enc = tokenizer(pair_a, pair_b, padding=True, truncation=True, return_tensors="pt")
                enc = tokenizer(
                    pair_a,
                    pair_b,
                    padding=True,
                    truncation=True,
                    max_length=model.config.max_position_embeddings,
                    return_tensors="pt",
                )
                # Shape to (batch, num_choices, seq_len)
                for k in enc.keys():
                    seq_tensor = enc[k]
                    seq_len = seq_tensor.size(-1)  # after padding
                    enc[k] = seq_tensor.view(batch_len, num_choices, seq_len).to(device)
                out = model(**enc, output_attentions=True)
                logits = out.logits.view(-1, num_choices)
                preds = logits.argmax(-1).cpu()
                if task == "hellaswag":
                    # convert label strings ("0"–"3") to ints
                    labels = torch.tensor([int(l) for l in batch["label"]], dtype=torch.long)
                else:
                    answer_map = {ch: idx for idx, ch in enumerate("ABCD")}
                    labels = torch.tensor([answer_map.get(a, 0) for a in batch["answer"]], dtype=torch.long)
                res.add_performance(preds, labels)
                attn = torch.stack(out.attentions)[:, :len(preds), ...]
                res.add_gtd(attn.cpu())

        performance = res.acc
        gtd_single = res.gtd_single
        gtd_cross = res.gtd_cross

    del model
    torch.cuda.empty_cache()
    return performance, gtd_single, gtd_cross

###############################################################################
# 4. CORRELATION ACROSS CHECKPOINTS
###############################################################################

def analyse_checkpoints(ckpt_dir: str, task: str, *, sample_size: int = 500, device: str = "cuda") -> pd.DataFrame:

    ckpts = sorted(Path(ckpt_dir).glob("checkpoint-*"),
               key=lambda p: int(re.search(r"checkpoint-(\d+)", p.name).group(1)))
    rows = []
    for ckpt in ckpts:
        print(f"▶ {ckpt.name}")
        acc, gtd_s, gtd_c = evaluate_checkpoint(str(ckpt), task, sample_size=sample_size, device=device)
        rows.append({"checkpoint": ckpt.name, "acc": acc, "gtd_single": gtd_s, "gtd_cross": gtd_c})
    return pd.DataFrame(rows)

def correlation_table(df: pd.DataFrame) -> pd.DataFrame:
    r_s, p_s = pearsonr(df["acc"], df["gtd_single"])
    r_c, p_c = pearsonr(df["acc"], df["gtd_cross"])
    return pd.DataFrame({
        "GTD type": ["single", "cross"],
        "r": [r_s, r_c],
        "p": [p_s, p_c],
    })

###############################################################################
# 5. ENTRY POINT ──────────────────────────────────────────────────────────────
###############################################################################

if __name__ == "__main__":
    import argparse
    import re
    ckpt_dir = "/home/leena/attention/full_training/checkpoints/small/original_smallbert2/checkpoint-150000/racemid"
    task = "race"
    sample = 1200

    df = analyse_checkpoints(ckpt_dir, task, sample_size=sample, device=device)
    print("\n==== RAW METRICS ====")
    print(df)

    corr = correlation_table(df)
    print("\n==== CORRELATION ====")
    print(corr)

    out = Path("/home/leena/attention/full_training/rbt_res") / f"performance_gtd_{task}.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")
