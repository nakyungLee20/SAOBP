import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import evaluate
import math
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    BertForSequenceClassification,
)
import wandb
from tqdm import tqdm

GLUE_TASKS = ["cola", "mrpc", "rte", "sst2", "stsb", "wnli", "mnli", "qnli", "qqp"]

class CustomSelfAttention(nn.Module):
    """
    λ(layer) = (alpha0 + slope * layer_id) / (√d_k · num_heads)
    """
    def __init__(self, base_attn: nn.Module, layer_id: int, config):
        super().__init__()
        self.base_attn = base_attn
        self.layer_id  = layer_id
        # λ 하이퍼파라미터를 config 에서 읽음 (fallback = Mini 실험값)
        self.alpha0 = getattr(config, "bp_alpha0", 2.45)
        self.slope  = getattr(config, "bp_slope", 0.5)

    def update_attention_potts_vectorized(self, basic_attention, alpha):
        B, H, L, _ = basic_attention.shape  # 마지막 차원도 L

        alpha = alpha.view(1, H, 1, 1)                                       # (1,H,1,1) → broadcast
        exp_alpha = torch.exp(alpha)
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

        # Calculate lambda layer-wise
        H = self.base_attn.num_attention_heads
        d_k = self.base_attn.attention_head_size
        lam = (self.alpha0 + self.slope * self.layer_id) / (math.sqrt(d_k) * H)
        lam_vec = torch.full((H,), lam, device=probs.device)          # (H,)
        probs = self.update_attention_potts_vectorized(probs, lam_vec)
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


class CustomBertForSequenceClassification(BertForSequenceClassification):
    def __init__(self, config):
        super().__init__(config)
        # self.model.bert.encoder.layer … 에 CustomSelfAttention 적용
        for lid, layer in enumerate(self.bert.encoder.layer):
            layer.attention.self = CustomSelfAttention(layer.attention.self, layer_id=lid, config=config)


def get_task_text_keys(task_name):
    if task_name in ["mrpc", "rte", "stsb", "wnli"]:
        return ("sentence1", "sentence2")
    elif task_name == "qnli":
        return ("question", "sentence")
    elif task_name in ["cola", "sst2"]:
        return ("sentence", None)
    elif task_name == "mnli":
        return ("premise","hypothesis")
    elif task_name == "qqp":
        return ("question1", "question2")
    else:
        raise ValueError(f"Unrecognized task name: {task_name}")

def get_num_labels(task_name):
    if task_name == "mnli":
        return 3
    elif task_name == "stsb":
        return 1  # regression
    else:
        return 2

def tokenize_function(examples, tokenizer, text_keys):
    text_key1, text_key2 = text_keys
    if text_key2 is None:
        return tokenizer(examples[text_key1], truncation=True, padding="max_length", max_length=128)
    else:
        return tokenizer(examples[text_key1], examples[text_key2], truncation=True, padding="max_length", max_length=128)

def compute_metrics_fn(task_name):
    if task_name == "stsb":
        stsb_metric = evaluate.load("glue", "stsb")
        def compute_metrics_for_stsb(eval_preds):
            logits, labels = eval_preds
            # For regression, logits are of shape (batch_size, 1)
            logits = logits.squeeze()
            return stsb_metric.compute(predictions=logits, references=labels)
        return compute_metrics_for_stsb
    else:
        # For classification tasks
        glue_metric = evaluate.load("glue", task_name)
        def compute_metrics_for_classification(eval_preds):
            logits, labels = eval_preds
            predictions = np.argmax(logits, axis=-1)
            return glue_metric.compute(predictions=predictions, references=labels)
        return compute_metrics_for_classification


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Load model
    md_ckpt = "checkpoints/mini/bp_mp_minibert"
    tok_ckpt = "/checkpoints/mini/bp_mp_minibert"
    tokenizer = AutoTokenizer.from_pretrained(tok_ckpt)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    for task_name in tqdm(GLUE_TASKS):
        print(f"\n========== Fine-tuning on {task_name.upper()} ==========\n")
        wandb.init(project="pca_verify", name=f"bp_high_{task_name}")

        raw_dataset = load_dataset("glue", task_name)
        text_keys = get_task_text_keys(task_name)

        def tokenize_fn(example_batch):
            return tokenize_function(example_batch, tokenizer, text_keys)
        tokenized_dataset = raw_dataset.map(tokenize_fn, batched=True)

        if task_name == "stsb":
            tokenized_dataset = tokenized_dataset.rename_column("label", "labels")
        else:
            tokenized_dataset = tokenized_dataset.rename_column("label", "labels")
        tokenized_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"] + (["token_type_ids"] if "token_type_ids" in tokenized_dataset["train"].column_names else []))

        model = CustomBertForSequenceClassification.from_pretrained(md_ckpt, num_labels=get_num_labels(task_name))   # weights 자동 로드
        model.to(device)

        compute_metrics = compute_metrics_fn(task_name)
        output_dir=f"./checkpoints/bp_high_minibert/{task_name}"
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs = 4,
            evaluation_strategy="steps",
            eval_steps=200,
            save_strategy="steps",
            save_steps=400,
            save_total_limit=2,
            logging_steps=100,
            learning_rate=5e-5,
            lr_scheduler_type="linear",
            warmup_ratio=0.06,
            weight_decay = 0.01,
            per_device_train_batch_size=64,
            per_device_eval_batch_size=64,
            load_best_model_at_end=True,  # Best 모델 자동 로드
            greater_is_better=True,
            seed=42,
            metric_for_best_model={"cola": "matthews_correlation", "stsb": "pearson"}.get(task_name, "accuracy"),  # example choice
            report_to="wandb",
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_dataset["train"],
            eval_dataset=tokenized_dataset["validation_matched"] if task_name == "mnli" else tokenized_dataset["validation"],
            tokenizer=tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
        )

        torch.cuda.empty_cache()
        trainer.train()
        trainer.save_model(os.path.join(output_dir, "final_model")) # save finetuned model
        tokenizer.save_pretrained(os.path.join(output_dir, "final_model"))
        wandb.finish()

if __name__ == "__main__":
    main()
