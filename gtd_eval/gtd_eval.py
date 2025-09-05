import os, re, math, json, glob, random, argparse
from pathlib import Path
import numpy as np, pandas as pd
import torch, networkx as nx
from scipy.stats import pearsonr, spearmanr
import seaborn as sns, matplotlib.pyplot as plt
import wandb, datasets, transformers
from transformers import AutoTokenizer

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ------------------------------------------------------------------
def gtd_tensor(attn, beta=0.9, K=4, eps=1e-12):
    """attn [T,T] torch → scalar GTD (fraction form)."""
    P = attn.softmax(-1) if attn.max() > 1 else attn
    G, P_t = torch.zeros_like(P), P.clone()
    for t in range(2, K + 1):
        P_t = P_t @ P
        G += (beta ** (t - 1)) * P_t
    dire = (P ** 2).sum(); indi = (G ** 2).sum()
    return (indi / (dire + indi + eps)).item()

def graph_cc_bc(mat, keep=40, thr=1e-4):
    """fast CC/BC on a subsampled token graph."""
    if torch.is_tensor(mat): mat = mat.cpu().numpy()
    L = mat.shape[0]
    deg = mat.sum(1)
    top = deg.argsort()[-keep:]
    rest = np.setdiff1d(np.arange(L), top)
    subs = np.concatenate([top, np.random.choice(rest, keep - len(top), replace=False)])
    A = mat[subs][:, subs]

    import igraph as ig
    g = ig.Graph.Weighted_Adjacency(A.tolist(), mode="DIRECTED", attr="w")
    # inv = [1 / w if w > thr else 1e6 for w in g.es["w"]]
    inv = [-math.log(w + 1e-8) for w in g.es["w"]] 
    g.es["dist"] = inv

    cc = np.mean(g.closeness(mode="OUT", weights="dist"))
    bc = np.mean(g.betweenness(directed=True, weights="dist")) / ((keep - 1) * (keep - 2))
    return cc, bc

def build_loader(task, tokenizer, split, batch_size):
    if task == "wikitext":
        raw = datasets.load_dataset("wikitext", "wikitext-103-raw-v1", split=split)
        block_size = 128
        def _group(examples):
            txt = tokenizer(examples["text"], return_tensors="pt",truncation=True,  max_length=block_size+1, padding="max_length")
            inp  = txt["input_ids"][:, :-1]
            lbl  = txt["input_ids"][:, 1:]
            attn = txt["attention_mask"][:, :-1]
            return {"input_ids": inp, "labels": lbl, "attention_mask": attn}
        proc = raw.map(_group, batched=True, remove_columns=raw.column_names)
        proc.set_format("torch")
        return torch.utils.data.DataLoader(proc, batch_size=batch_size, shuffle=False)
    
    if task == "squad":                     # QA  (start/end span)
        raw = datasets.load_dataset("squad", split=split)   # train/dev 
        max_len, doc_stride = 384, 128

        def _prep(example):
            tok_out = tokenizer(
                example["question"],
                example["context"],
                truncation="only_second",
                max_length=max_len,
                stride=doc_stride,
                return_offsets_mapping=True,
                padding="max_length",
            )
            offsets = tok_out.pop("offset_mapping")
            start_char = example["answers"]["answer_start"][0]
            ans_len    = len(example["answers"]["text"][0])
            end_char   = start_char + ans_len

            # char → token span
            s_tok = e_tok = 0
            for idx, (o_s, o_e) in enumerate(offsets):
                if o_s <= start_char < o_e:  s_tok = idx
                if o_s <  end_char <= o_e:   e_tok = idx
            if s_tok > e_tok:                # truncated 예외
                s_tok = e_tok = 0

            tok_out["start_positions"] = s_tok
            tok_out["end_positions"]   = e_tok
            return tok_out

        proc = raw.map(_prep, remove_columns=raw.column_names)
        proc.set_format("torch")
        return torch.utils.data.DataLoader(proc, batch_size=batch_size, shuffle=False)

    if task == "sst2":                       # GLUE classification
        raw = datasets.load_dataset("glue", "sst2", split=split)
        def _proc(x):
            enc = tokenizer(x["sentence"], truncation=True, padding="max_length", max_length=128)
            return {**enc, "labels": x["label"]}
        proc = raw.map(_proc, remove_columns=raw.column_names)
        proc.set_format("torch")
        return torch.utils.data.DataLoader(proc, batch_size=batch_size, shuffle=False)
    
    if task == "qnli":                      # GLUE 자연어추론 (2-way CLS)
        raw = datasets.load_dataset("glue", "qnli", split=split)
        def _proc(x):
            enc = tokenizer(
                x["question"], x["sentence"],
                truncation=True, padding="max_length", max_length=128
            )
            return {**enc, "labels": x["label"]}
        proc = raw.map(_proc, remove_columns=raw.column_names)
        proc.set_format("torch")
        return torch.utils.data.DataLoader(proc, batch_size=batch_size, shuffle=False)

    if task == "hellaswag":                  # MultipleChoice (4 options)
        raw = datasets.load_dataset("hellaswag", split=split)
        def _proc(x):
            if "endings" in x and isinstance(x["endings"], (list, tuple)):
                cand = list(x["endings"])          # ['...', '...', '...', '...']
            else:                                  # (백업) ending0~3 형식
                cand = [x[f"ending{i}"] for i in range(4)]
            if "ctx" in x:
                ctx = [x["ctx"]] * 4
            else:
                ctx_ctx = x.get("ctx_a", "") + x.get("ctx_b", "")
                ctx = [ctx_ctx] * 4
            # ③ 토크나이즈 → (4, L) 텐서 → reshape
            tok_out = tokenizer(ctx, cand,
                truncation=True, padding="max_length", max_length=128,
            )
            out = {k: torch.tensor(tok_out[k]).view(4, -1) for k in ["input_ids", "attention_mask"]}
            out["labels"] = int(x["label"]) if isinstance(x["label"], str) else x["label"]
            return out
        ds = raw.map(_proc, remove_columns=raw.column_names)
        ds.set_format("torch")
        return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False)

    if task == "race":                       # RACE-Middle MultipleChoice
        raw = datasets.load_dataset("race", "middle", split=split)
        def _proc(ex):
            first, second = [], []
            for art, q, opts in zip(ex["article"], ex["question"], ex["options"]):
                first.extend([art + " " + q] * 4); second.extend(opts)
            enc = tokenizer(first, second, truncation=True, padding="max_length", max_length=384)
            ids, masks = [], []
            for i in range(len(ex["article"])):
                ids  .append(enc["input_ids"][i*4:(i+1)*4])
                masks.append(enc["attention_mask"][i*4:(i+1)*4])
            ans = [ "ABCD".index(a) for a in ex["answer"] ]
            return {"input_ids": ids, "attention_mask": masks, "labels": ans}
        proc = raw.map(_proc, batched=True, remove_columns=raw.column_names)
        proc.set_format("torch")
        return torch.utils.data.DataLoader(proc, batch_size=batch_size, shuffle=False)

    raise ValueError(f"Unknown task {task}")

# ------------------------------------------------------------------
### 3.  Metric helpers per task (accuracy / ppl etc.) --------------
def batch_metric(task, logits, labels):
    if task in ("hellaswag", "race", "sst2", "qnli"):
        return (logits.argmax(-1) == labels).float().mean().item()
    if task == "squad":
        start_log, end_log      = logits          # 각각 [B, L]
        start_gold, end_gold    = labels
        ok = (start_log.argmax(-1) == start_gold) & (end_log.argmax(-1) == end_gold)
        return ok.float().mean().item()
    if task == "wikitext": 
        loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="none")
        shift_logits = logits[:, :-1].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1))
        ppl = torch.exp(loss.mean()).item()
        return ppl   
    return float("nan")

def eval_checkpoint(task, ckpt_dir, val_loader):
    tok = val_loader.dataset.features             # tokeniser already owned by loader
    if task == "wikitext":
        model = transformers.AutoModelForCausalLM.from_pretrained(ckpt_dir).to(DEVICE).eval()
    elif task in ("hellaswag", "race"):
        model = transformers.AutoModelForMultipleChoice.from_pretrained(ckpt_dir).to(DEVICE).eval()
    elif task in ("sst2", "qnli"):
        model = transformers.AutoModelForSequenceClassification.from_pretrained(ckpt_dir).to(DEVICE).eval()
    elif task == "squad":
        model = transformers.AutoModelForQuestionAnswering.from_pretrained(ckpt_dir).to(DEVICE).eval()
    else:
        raise ValueError(f"Unknown task {task}")

    gtds, ccs, bcs, accs = [], [], [], []
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            out = model(**batch, output_attentions=True)
            attn = torch.stack(out.attentions).mean(0)    # [B,H,T,T]

            # ─── logits / labels 준비 ───
            if task == "squad":
                logits  = (out.start_logits, out.end_logits)
                labels  = (batch["start_positions"], batch["end_positions"])
            else:
                logits  = out.logits
                labels  = batch["labels"]

            accs.append(batch_metric(task, logits, labels))

            for head in attn:                       # iterate over heads [B,T,T]
                gtds.extend([ gtd_tensor(m) for m in head ])     # per sample
                for mat in head:
                    c, b = graph_cc_bc(mat)
                    ccs.append(c); bcs.append(b)

    # r_cc, p_cc = pearsonr(gtds, ccs)
    # r_bc, p_bc = pearsonr(gtds, bcs)
    # r_acc, p_acc = pearsonr(gtds, accs)
    # print(f"{ckpt_dir}\nr_cc:{r_cc:.3f}, p_cc:{p_cc:.3f}, r_bc:{r_bc:.3f}, p_bc:{p_bc:3f}, r_acc:{r_acc:3f}, p_acc:{p_acc:3f}")
    return np.array(gtds), np.array(ccs), np.array(bcs), np.mean(accs)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="folder with subdirs task_name/CKPT/checkpoint-*")
    parser.add_argument("--tasks", default="sst2,hellaswag,race")
    parser.add_argument("--split", default="validation[:512]")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",")]
    summary_rows = []

    if args.wandb:
        run = wandb.init(project="BC_CC_GTD", name=f"multi_task_{Path(args.root).name}")
    else:
        run = None

    for task in tasks:
        print(f"\n=== {task.upper()} ===")
        # task_dir = Path(args.root) / task
        task_dir = Path(args.root)
        ckpts = sorted(task_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))

        # build val loader once per task
        # tokenizer = transformers.AutoTokenizer.from_pretrained(ckpts[0])
        tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        val_loader = build_loader(task, tokenizer, args.split, args.batch)
        hist_task = []   

        for ck in ckpts:
            step = int(ck.name.split("-")[-1])
            gtd, cc, bc, acc = eval_checkpoint(task, ck, val_loader)
            gtd_mean, acc_mean = gtd.mean(), acc
            hist_task.append((step, gtd_mean, acc_mean))   # △ 기록

            r_cc, p_cc = pearsonr(gtd, cc);  r_bc, p_bc = pearsonr(gtd, bc)
            summary_rows.append(dict(task=task, step=step,
                                     gtd=gtd_mean, acc=acc_mean,
                                     r_cc=r_cc, p_cc=p_cc, r_bc=r_bc, p_bc=p_bc))

            tag = f"{task}_{step}"
            print(f"{tag:15}  ACC={acc_mean:.3f}  GTD={gtd_mean:.4f}"
                  f"  r(GTD,CC)={r_cc:.3f}  r(GTD,BC)={r_bc:.3f}")

            # ---------- plots ----------
            df_tmp = pd.DataFrame({"GTD": gtd, "CC": cc, "BC": bc})
            for name, vec in [("CC", cc), ("BC", bc)]:
                ax = sns.jointplot(x=gtd, y=vec, kind="hex", color="steelblue")
                ax.set_axis_labels("GTD", name)
                ax.fig.suptitle(f"{tag}: {name} vs GTD  r={pearsonr(gtd, vec)[0]:.2f}")
                plt.tight_layout()
                png = Path(task_dir) / f"{tag}_{name}.png"
                ax.fig.savefig(png); plt.close(ax.fig)
                if run: run.log({f"{tag}/{name}_plot": wandb.Image(str(png))})

            if run:
                run.log({f"{tag}/ACC": acc_mean,
                         f"{tag}/GTD_mean": gtd_mean,
                         f"{tag}/r_cc": r_cc,
                         f"{tag}/r_bc": r_bc})

        df_task = pd.DataFrame(hist_task, columns=["step", "gtd", "acc"])
        csv_path = Path(task_dir) / f"{task}_ckpt_level.csv"
        df_task.to_csv(csv_path, index=False)

        r_acc, p_acc = pearsonr(df_task.gtd, df_task.acc)
        print(f"[{task}] checkpoint-level r(GTD,ACC) = {r_acc:.3f}  p={p_acc:.3g}")

        ax = sns.scatterplot(data=df_task, x="gtd", y="acc")
        ax.set_title(f"{task}: ACC vs GTD  r={r_acc:.2f}")
        png = Path(task_dir) / f"{task}_ACC_vs_GTD.png"
        plt.tight_layout();  ax.get_figure().savefig(png); plt.close()

        if run:
            run.log({f"{task}/ACC_GTD_scatter": wandb.Image(str(png)),
                f"{task}/r_gtd_acc": r_acc,
                f"{task}/p_gtd_acc": p_acc})

    # master CSV
    pd.DataFrame(summary_rows).to_csv(Path(args.root) / "gtd_summary.csv", index=False)
    if run: run.finish()

if __name__ == "__main__":
    main()
