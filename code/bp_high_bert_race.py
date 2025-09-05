from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoModelForMultipleChoice,
    TrainingArguments, Trainer, DataCollatorForMultipleChoice
)
from transformers.models.bert import BertForMultipleChoice, BertPreTrainedModel
import evaluate, numpy as np, torch, random, os, tqdm
import wandb
import torch.nn as nn
import torch.nn.functional as F
import math
import json

# --------------------- 0. COMMON SETUP ----------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED   = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
BATCH      = 32                # GPU 12 GB 기준
MAX_LEN    = 384
EVAL_STEPS = 500
EPOCH = 4
MODELS = {                      # ≈11 M · 29 M · 41 M
    "mini":   "/checkpoints/mini/bp_high_minibert",
    "small":  "/checkpoints/small/bp_high_smallbert",
    "medium": "/checkpoints/medi/bp_high_medibert",
}
HPS = {"mini": 4e-5, "small": 3e-5, "medium": 2e-5}
LAMBDA = {"mini": 0.2, "small": 0.08, "medium": 0.05}

metric_acc = evaluate.load("accuracy")
def compute_metrics(p):
    pred = np.argmax(p.predictions, axis=1)
    return {"accuracy": metric_acc.compute(predictions=pred, references=p.label_ids)["accuracy"]}

# ------------------------------------------------------------------------------
# 1. DATA-SET-SPECIFIC PRE-PROCESSORS
# ------------------------------------------------------------------------------
def pack_mc(enc, n):
    """(n*4, L) lists → (n, 4, L) 중첩 리스트로 재구성"""
    ids   = enc["input_ids"]
    masks = enc["attention_mask"]
    ids   = [ids  [i*4:(i+1)*4] for i in range(n)]      # list[n][4][L]
    masks = [masks[i*4:(i+1)*4] for i in range(n)]
    return ids, masks

def prep_hellaswag(batch, tok):
    n = len(batch["ctx"])
    first, second = [], []
    for ctx, ends in zip(batch["ctx"], batch["endings"]):
        first.extend([ctx]*4)
        second.extend(ends)

    enc = tok(first, second, truncation=True, padding="max_length", max_length=MAX_LEN)
    ids, masks = pack_mc(enc, n)
    return {
        "input_ids":      ids,
        "attention_mask": masks,
        "labels":         [int(l) for l in batch["label"]],          # already length n
    }

def prep_race(batch, tok):
    n = len(batch["article"])
    first, second = [], []
    for art, q, opts in zip(batch["article"], batch["question"], batch["options"]):
        first.extend([art + " " + q]*4)
        second.extend(opts)

    enc = tok(first, second, truncation=True, padding="max_length", max_length=MAX_LEN)
    ids, masks = pack_mc(enc, n)
    label_map = {"A":0,"B":1,"C":2,"D":3}
    labels = [label_map[a] for a in batch["answer"]]
    return {
        "input_ids":      ids,
        "attention_mask": masks,
        "labels":         labels,
    }

TASKS = {
    "hellaswag": dict(
        loader=lambda: load_dataset("hellaswag", trust_remote_code=True)["train"], preprocess=prep_hellaswag),
    "race_mid": dict(
        loader=lambda: load_dataset("race","middle", trust_remote_code=True)["train"], preprocess=prep_race),
}

# ------------------------------------------------------------------------------
# 2. TRAIN-LOOP OVER MODELS × TASKS
# ------------------------------------------------------------------------------
dc_mc = DataCollatorForMultipleChoice(tokenizer=None)
results_list = []
for mtag, mckpt in MODELS.items():
    tok = AutoTokenizer.from_pretrained(mckpt, use_fast=True)
    dc_mc.tokenizer = tok

    if mtag == "mini":
        mckpt = mckpt + "/checkpoint-60000"
    elif mtag == "small":
        mckpt = mckpt + "/checkpoint-150000"
    elif mtag == "medium":
        mckpt = mckpt + "/checkpoint-245000"

    # Customed algorithm loading
    class CustomSelfAttention(nn.Module):
        def __init__(self, base_attn: nn.Module):
            super().__init__()
            # Keep the original attention sub‑module for Q,K,V & dense projection
            self.base_attn = base_attn
            self.gate_values = None   
        
        def update_attention_potts_vectorized(self, basic_attention, alpha=LAMBDA[mtag]):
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

    class CustomBertForMultipleChoice(BertForMultipleChoice):
        def __init__(self, config):
            super().__init__(config)              
            for layer in self.bert.encoder.layer:  
                layer.attention.self = CustomSelfAttention(layer.attention.self)
            self.post_init()

    model = CustomBertForMultipleChoice.from_pretrained(mckpt)
    # resize the embedding size
    old_pe = model.bert.embeddings.position_embeddings
    old_max, dim = old_pe.weight.shape
    new_max = MAX_LEN
    new_pe = nn.Embedding(new_max, dim)
    new_pe.weight.data[:old_max].copy_(old_pe.weight.data)
    model.bert.embeddings.position_embeddings = new_pe
    model.config.max_position_embeddings = new_max  # QA head config     
    model.bert.config.max_position_embeddings = new_max  # BertModel config
    new_position_ids = torch.arange(new_max, dtype=torch.long).unsqueeze(0)  # [1,384]
    model.bert.embeddings.register_buffer("position_ids", new_position_ids)
    model.bert.embeddings.register_buffer("token_type_ids", torch.zeros((1, new_max), dtype=torch.long),persistent=False)
    model.to(device)

    for ttag, tinfo in TASKS.items():
        print(f"\n===bp_norm_{mtag}_{ttag}===")
        wandb.init(project="global_feature", name=f"bp_high_{mtag}_{ttag}")

        raw = tinfo["loader"]().train_test_split(test_size=0.02, seed=SEED)
        proc = raw.map(lambda x: tinfo["preprocess"](x, tok),
                       batched=True, remove_columns=raw["train"].column_names)
        proc.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

        output_dir=f"{mckpt}/{ttag}"
        args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=EPOCH,
            per_device_train_batch_size=BATCH,
            per_device_eval_batch_size=BATCH,
            learning_rate=HPS[mtag],
            lr_scheduler_type="linear",
            evaluation_strategy="steps",
            eval_steps=EVAL_STEPS,
            save_strategy="steps",
            save_steps=EVAL_STEPS,
            save_total_limit=2,
            logging_steps=200,
            warmup_ratio=0.06,
            weight_decay=0.01,
            fp16=False,
            bf16=True,
            load_best_model_at_end=True,
            metric_for_best_model="eval_accuracy",
            greater_is_better=True,
            seed=SEED,
            report_to="wandb",
        )

        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=proc["train"],
            eval_dataset=proc["test"],
            tokenizer=tok,
            data_collator=dc_mc,
            compute_metrics=compute_metrics,
        )

        torch.cuda.empty_cache()
        trainer.train()
        trainer.save_model(os.path.join(output_dir, "final_model")) # save finetuned model
        res = trainer.evaluate()
        print(f"✓ {mtag} on {ttag}: acc={res['eval_accuracy']:.3f}")
        results_list.append({
            "model": mtag,
            "dataset": ttag,
            "accuracy": res['eval_accuracy']
        })
        wandb.finish()

# After all loops, save to JSON
with open("bp_high_all_results.json", "w") as f:
    json.dump(results_list, f, indent=2)
