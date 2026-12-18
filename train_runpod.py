"""Step 5b: QLoRA fine-tuning of Qwen2.5-7B-Instruct on a RunPod RTX 4090 (24 GB).

Reads the same chat-messages JSONL files as the Mac pipeline (results/dataset/{train,val}.jsonl).
Mask the prompt in the loss so training signal comes only from the assistant (facts JSON +
explanation sentences), the same convention `mlx_lm lora --mask-prompt` uses.

Usage on the pod (see RUNPOD.md):
    python train_runpod.py --out models/lora_7b

After training, pull models/lora_7b/* back to the Mac and run:
    python scoreboard.py --base-model Qwen/Qwen2.5-7B-Instruct --adapter-path models/lora_7b ...
"""
import argparse
import json
import os
from dataclasses import dataclass

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          TrainingArguments)
from trl import SFTConfig, SFTTrainer


def load_chat_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def build_dataset(path):
    """TRL SFTTrainer expects a dataset with a 'messages' column (chat format)."""
    rows = [{"messages": d["messages"]} for d in load_chat_jsonl(path)]
    return Dataset.from_list(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--train", default="results/dataset/train.jsonl")
    p.add_argument("--val", default="results/dataset/val.jsonl")
    p.add_argument("--out", default="models/lora_7b")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--max-seq-length", type=int, default=1800)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # ---------- 4-bit base ----------
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb,
                                                 device_map="auto", torch_dtype=torch.bfloat16)
    model = prepare_model_for_kbit_training(model)

    # ---------- LoRA adapters ----------
    lora = LoraConfig(r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                      bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    # ---------- data ----------
    train_ds = build_dataset(args.train)
    val_ds = build_dataset(args.val)
    print(f"train: {len(train_ds)}, val: {len(val_ds)}")

    # ---------- trainer ----------
    cfg = SFTConfig(output_dir=args.out,
                    num_train_epochs=args.epochs,
                    per_device_train_batch_size=args.batch_size,
                    gradient_accumulation_steps=args.grad_accum,
                    learning_rate=args.learning_rate,
                    lr_scheduler_type="cosine",
                    warmup_ratio=0.03,
                    bf16=True,
                    max_length=args.max_seq_length,
                    completion_only_loss=True,                       # mask the prompt (same as mlx-lm --mask-prompt)
                    logging_steps=25,
                    eval_strategy="steps",
                    eval_steps=200,
                    save_strategy="steps",
                    save_steps=200,
                    save_total_limit=2,
                    seed=args.seed,
                    report_to="none",
                    gradient_checkpointing=True,
                    optim="paged_adamw_8bit")

    trainer = SFTTrainer(model=model, args=cfg, train_dataset=train_ds, eval_dataset=val_ds,
                         processing_class=tok)
    trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(f"saved adapter to {args.out}")


if __name__ == "__main__":
    main()
