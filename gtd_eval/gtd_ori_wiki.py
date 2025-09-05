from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoModelForMultipleChoice, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, DataCollatorWithPadding, TrainerCallback
)
import evaluate, numpy as np, torch, random, os, tqdm
import wandb
import torch.nn as nn
import json
import evaluate, numpy as np, torch, random, os, json
import wandb
import torch.nn as nn
from scipy.stats import pearsonr
from tqdm.auto import tqdm

# --------------------- 0. COMMON SETUP ----------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED   = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
BATCH      = 32                # GPU 12 GB 기준
MAX_LEN    = 128
EVAL_STEPS = 200
MODELS = {
    "mini": "/checkpoints/mini/original_minibert",
    "small": "/checkpoints/small/original_smallbert2",
    "medium": "/checkpoints/medi/original_medibert",
}
HP = {
    "mini":   dict(lr=6e-5, save=200, epoch=4),
    "small":  dict(lr=5e-5, save=200, epoch=4),
    "medium": dict(lr=4e-5, save=200, epoch=3),
}

def compute_metrics_fn(task_name): # For classification tasks
    glue_metric = evaluate.load("glue", task_name)
    def compute_metrics_for_classification(eval_preds):
        logits, labels = eval_preds
        predictions = np.argmax(logits, axis=-1)
        return glue_metric.compute(predictions=predictions, references=labels)
    return compute_metrics_for_classification

def prep_sst2(batch, tok, max_len=128):
    enc = tok(batch["sentence"],truncation=True, padding="max_length", max_length=max_len)
    return {
        "input_ids":      enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "labels":         batch["label"],
    }

# ──────── 1-B.  build_loader 변경 ─────────────────────────────────
def build_sst2_dataset(tokenizer):
    raw  = load_dataset("glue", "sst2")
    raw  = raw["train"].train_test_split(test_size=0.05, seed=SEED)
    proc = raw.map(lambda x: prep_sst2(x, tokenizer),
                   batched=True, remove_columns=raw["train"].column_names)
    proc.set_format("torch")
    return proc["train"], proc["test"]

# Compute GTD
# ───────── metrics helpers ──────────────────────────────────────────────
def compute_gtd_entropy(attn, beta=0.9, K=4, eps=1e-12):
    """
    attn : [B, H, L, L] (raw score or softmax 이미 허용)
    반환 : sample_gtd [B,] , sample_ent [B,]
    """
    P = attn.softmax(-1) if attn.max() > 1 else attn
    G, P_t = torch.zeros_like(P), P.clone()
    for t in range(2, K + 1):
        P_t = torch.matmul(P_t, P)
        G  += (beta ** (t - 1)) * P_t

    direct   = (P**2).sum((-1, -2))                 # [B,H]
    indirect = (G**2).sum((-1, -2))                 # [B,H]
    gtd      = indirect / (indirect + direct + eps) # [B,H]
    sample_gtd = gtd.mean(dim=1)                    # [B,]

    Z = G.sum(-1, keepdim=True) + eps
    p = G / Z
    H = -(p * (p + eps).log()).sum(-1)              # [B,H,L]→[B,H]
    sample_ent = H.mean(dim=1)                      # [B,]
    return sample_gtd, sample_ent

def eval_gtd_pipeline(attn_batch, logits, batch, *, task_name, beta=0.9, K=4):
    """
    Return: dict(gtd_mean, ent_mean, sample_corr_r, sample_corr_p, …)
    """
    CLS_TASKS = {"hellaswag", "sst2", "rte", "qnli", "mnli"}

    # ─── task metric (ppl 또는 accuracy) ───────────────────────────────
    if task_name in CLS_TASKS:
        vec_metric = (logits.argmax(-1) == batch["labels"]).float()  # accuracy
    else:                           # 예: LM ppl → -NLL (높을수록 ↑)
        loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
        seq_nll  = loss_fct(
            logits.view(-1, logits.size(-1)),
            batch["labels"].view(-1)
        ).view(logits.size(0), -1).sum(1)           # [B,]
        vec_metric = (-seq_nll)                     # higher-is-better

    # ─── GTD & entropy ────────────────────────────────────────────────
    sample_gtd, sample_ent = compute_gtd_entropy(attn_batch,
                                                 beta=beta, K=K)
    gtd_mean = sample_gtd.mean().item()
    ent_mean = sample_ent.mean().item()

    # ─── 상관계수 ─────────────────────────────────────────────────────
    x = sample_gtd.cpu().numpy()
    y = vec_metric.float().cpu().numpy()
    r, p = (float("nan"), float("nan"))
    if x.size == y.size and x.size > 1 and np.std(y) > 0:
        r, p = pearsonr(x, y)

    return dict(
        gtd_mean=gtd_mean,
        ent_mean=ent_mean,
        metric_mean=y.mean().item(),
        corr_r=r, corr_p=p
    )

class GTDCallback(TrainerCallback):
    def __init__(self, trainer: Trainer, task_name="sst2", beta=0.9, K=4):
        self.trainer  = trainer
        self.task = task_name; self.beta=beta; self.K=K
        self.step_hist, self.gtd_hist, self.acc_hist = [], [], []

    def on_evaluate(self, args, state, control, **kw):
        model  = self.trainer.model.eval()
        device = model.device
        dl     = self.trainer.get_eval_dataloader()   # 전체 val

        all_logits, all_labels, all_attn = [], [], []
        for b in tqdm(dl, desc="GTD-eval", leave=False):
            b = {k:v.to(device) for k,v in b.items()}
            with torch.no_grad():
                out = model(**b, output_attentions=True)
            all_logits.append(out.logits.cpu())
            all_labels.append(b["labels"].cpu())
            # out.attentions: List[L] of (B,H,T,T)
            layer_stack = torch.stack(out.attentions).mean(0).cpu()
            all_attn.append(layer_stack)

        logits = torch.cat(all_logits)                 # (N,2)
        labels = torch.cat(all_labels)                 # (N,)
        attn   = torch.cat(all_attn)                   # (N,H,T,T)

        d = eval_gtd_pipeline(attn, logits, {"labels":labels},
                              task_name=self.task, beta=self.beta, K=self.K)

        wandb.log({
            "step": state.global_step,
            "eval_GTD_mean":  d["gtd_mean"],
            "eval_Ent_mean":  d["ent_mean"],
            "eval_Acc_mean":  d["metric_mean"],
            "eval_sample_r":  d["corr_r"],
            "eval_sample_p":  d["corr_p"],
        })

        self.step_hist.append(state.global_step)
        self.gtd_hist.append(d["gtd_mean"])
        self.acc_hist.append(d["metric_mean"])

        return control
    
    def on_train_end(self, args, state, control, **kw):
        if len(self.gtd_hist) > 1:
            r, p = pearsonr(self.gtd_hist, self.acc_hist)
            print(f"[GTD↔Acc] checkpoint-level r={r:.4f}, p={p:.3g}")

            wandb.log({
                "checkpoint_corr/r": r,
                "checkpoint_corr/p": p,
            })

# Training Loop
dc_pad = DataCollatorWithPadding(tokenizer=None)

for mtag, mckpt in MODELS.items():
    tok = AutoTokenizer.from_pretrained(mckpt, use_fast=True)
    dc_pad.tokenizer = tok
    ckpt_path = {
        "mini":   f"{mckpt}/checkpoint-60000",
        "small":  f"{mckpt}/checkpoint-150000",
        "medium": f"{mckpt}/checkpoint-245000",
    }[mtag]

    # —— classification head ——  
    model = AutoModelForSequenceClassification.from_pretrained(
                ckpt_path, num_labels=2)
    train_ds, val_ds = build_sst2_dataset(tok)

    wandb.init(project="replicate", name=f"{mtag}_sst2")
    hp = HP[mtag]
    output_dir=f"{mckpt}/sst2_gtd_ckpt"
    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=hp["epoch"],
        per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=BATCH,
        learning_rate=hp["lr"],
        eval_steps=EVAL_STEPS,
        evaluation_strategy="steps",
        save_steps=hp["save"],
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        seed=SEED,
        report_to="wandb",
        lr_scheduler_type="linear",
        # save_total_limit=2,
        logging_steps=100,
        warmup_ratio=0.06,
        weight_decay=0.01,
        fp16=False,
        bf16=True,
    )

    compute_metrics = compute_metrics_fn("sst2")
    trainer = Trainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
        tokenizer=tok, data_collator=dc_pad, compute_metrics=compute_metrics,
    )
    trainer.add_callback(GTDCallback(trainer, task_name="sst2", beta=0.9, K=4))

    torch.cuda.empty_cache()
    trainer.train()
    trainer.save_model(os.path.join(output_dir, "final_model")) # save finetuned model
    wandb.finish()
