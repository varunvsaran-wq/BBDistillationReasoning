"""
train.py — QLoRA fine-tuning of Qwen2.5-3B-Instruct on teacher-distilled data.

Supports three conditions:
  A: answer_only   — student sees only the final answer
  B: reasoning_only — student sees only the CoT trace (no answer)
  C: full          — student sees reasoning + answer (standard distillation)

Usage:
    python scripts/train.py --condition c --data data/distilled/gsm8k_cot.jsonl
    python scripts/train.py --condition a --data data/distilled/gsm8k_cot.jsonl
    python scripts/train.py --condition b --data data/distilled/gsm8k_cot.jsonl
    python scripts/train.py --config configs/condition_c.yaml
"""

import argparse
import json
import os
from pathlib import Path

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer

# ── Defaults (overridable via CLI or YAML config) ──────────────────────────────

DEFAULTS = {
    "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
    "condition": "c",              # a | b | c
    "data": "data/distilled/gsm8k_cot.jsonl",
    "val_split": 0.05,             # fraction of data held out for validation
    "output_dir": None,            # auto-set per condition if None
    "num_train_epochs": 3,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 8,
    "learning_rate": 2e-4,
    "lr_scheduler_type": "cosine",
    "warmup_ratio": 0.05,
    "max_seq_length": 512,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "wandb_project": "BBDistillationReasoning",
    "seed": 42,
}


# ── Config loading ─────────────────────────────────────────────────────────────

def load_config(yaml_path: str | None, cli_overrides: dict) -> dict:
    cfg = dict(DEFAULTS)
    if yaml_path:
        with open(yaml_path) as f:
            cfg.update(yaml.safe_load(f))
    cfg.update({k: v for k, v in cli_overrides.items() if v is not None})
    if cfg["output_dir"] is None:
        cfg["output_dir"] = f"checkpoints/condition_{cfg['condition']}"
    return cfg


# ── JSONL loading ──────────────────────────────────────────────────────────────

def load_jsonl(path: str) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ── Chat formatting per condition ──────────────────────────────────────────────

def format_record(record: dict, condition: str, tokenizer) -> str:
    """
    Returns a fully formatted chat string ready for SFTTrainer.
    condition:
      a — answer only
      b — reasoning only (strip Answer: line)
      c — full response (reasoning + Answer: line)
    """
    question = record["question"]
    reasoning = record.get("teacher_reasoning", "").strip()
    answer = record.get("teacher_answer", "").strip()

    if condition == "a":
        assistant_content = f"Answer: {answer}"
    elif condition == "b":
        assistant_content = reasoning  # no Answer: line
    else:  # c
        if reasoning:
            assistant_content = f"{reasoning}\nAnswer: {answer}"
        else:
            assistant_content = f"Answer: {answer}"

    messages = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": assistant_content},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


# ── QLoRA setup ────────────────────────────────────────────────────────────────

def build_bnb_config() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def build_lora_config(cfg: dict) -> LoraConfig:
    return LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        # Qwen2.5 attention projection names
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=cfg["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
    )


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    cfg = load_config(args.config, vars(args))

    print(f"\n=== Training Condition {cfg['condition'].upper()} ===")
    print(f"Model:    {cfg['model_id']}")
    print(f"Data:     {cfg['data']}")
    print(f"Output:   {cfg['output_dir']}\n")

    # W&B
    if cfg.get("wandb_project"):
        os.environ.setdefault("WANDB_PROJECT", cfg["wandb_project"])
        os.environ.setdefault("WANDB_RUN_NAME", f"condition_{cfg['condition']}")

    # ── Load tokenizer ──
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ── Load model in 4-bit ──
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_id"],
        quantization_config=build_bnb_config(),
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, build_lora_config(cfg))
    model.print_trainable_parameters()

    # ── Build dataset ──
    records = load_jsonl(cfg["data"])
    print(f"Loaded {len(records)} training records.")

    formatted = [format_record(r, cfg["condition"], tokenizer) for r in records]

    # Train/val split
    n_val = max(1, int(len(formatted) * cfg["val_split"]))
    train_texts = formatted[n_val:]
    val_texts = formatted[:n_val]

    train_ds = Dataset.from_dict({"text": train_texts})
    val_ds = Dataset.from_dict({"text": val_texts})

    # ── Training args ──
    # Use bf16 on Ampere+, fall back to fp16 otherwise
    use_bf16 = torch.cuda.is_bf16_supported()
    training_args = TrainingArguments(
        output_dir=cfg["output_dir"],
        num_train_epochs=cfg["num_train_epochs"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg["lr_scheduler_type"],
        warmup_ratio=cfg["warmup_ratio"],
        bf16=use_bf16,
        fp16=not use_bf16,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="wandb" if cfg.get("wandb_project") else "none",
        seed=cfg["seed"],
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    # ── Trainer ──
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        dataset_text_field="text",
        max_seq_length=cfg["max_seq_length"],
        packing=False,
    )

    trainer.train()

    # Save final adapter
    final_path = Path(cfg["output_dir"]) / "final"
    trainer.save_model(str(final_path))
    tokenizer.save_pretrained(str(final_path))
    print(f"\nAdapter saved to {final_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for distillation conditions A/B/C.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    parser.add_argument("--condition", type=str, default=None, choices=["a", "b", "c"])
    parser.add_argument("--data", type=str, default=None, help="Path to distilled JSONL file")
    parser.add_argument("--model_id", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--num_train_epochs", type=int, default=None)
    parser.add_argument("--wandb_project", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    main()
