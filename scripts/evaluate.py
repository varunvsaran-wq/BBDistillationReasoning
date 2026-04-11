"""
evaluate.py — Evaluate a fine-tuned student (or baseline) on GSM8K and BBH.

Runs greedy decoding on each test question using batched inference,
extracts the predicted answer, and computes exact-match accuracy.
Optionally queries Claude Haiku as an upper-bound reference.

Usage:
    # Baseline (no adapter)
    python scripts/evaluate.py --config configs/eval_baseline.yaml

    # Fine-tuned condition C
    python scripts/evaluate.py --config configs/eval_condition_c.yaml

    # Teacher upper bound (Claude Haiku via API)
    python scripts/evaluate.py --config configs/eval_teacher.yaml
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm

# ── Constants ──────────────────────────────────────────────────────────────────

TEACHER_MODEL = "claude-haiku-4-5"

BBH_TASKS = [
    "multistep_arithmetic_two",
    "logical_deduction_five_objects",
    "date_understanding",
    "tracking_shuffled_objects_three_objects",
    "word_sorting",
    "causal_judgement",
]

EVAL_PROMPT = (
    "Solve the following problem step by step. Show your reasoning, then state your "
    "final answer on a new line as: \"Answer: <value>\"\n\n"
    "Problem: {question}"
)

BBH_PROMPT = "{few_shot}\n\nQ: {question}\nA:"


# ── Answer extraction ──────────────────────────────────────────────────────────

def extract_predicted_answer(output: str) -> str:
    """Pull the value after 'Answer:'; fall back to last number."""
    if "Answer:" in output:
        after = output.split("Answer:")[-1].strip()
        return after.split("\n")[0].strip()
    numbers = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", output)
    if numbers:
        return numbers[-1].replace(",", "")
    lines = [l.strip() for l in output.strip().splitlines() if l.strip()]
    return lines[-1] if lines else ""


def extract_gsm8k_truth(answer_str: str) -> str:
    match = re.search(r"####\s*(.+)", answer_str)
    return match.group(1).strip() if match else answer_str.strip()


def normalize(ans: str) -> str:
    return ans.strip().lower().replace(",", "").rstrip(".")


def is_correct(predicted: str, ground_truth: str) -> bool:
    return normalize(predicted) == normalize(ground_truth)


# ── Student model — batched inference ─────────────────────────────────────────

def load_student(model_id: str, adapter_path: str | None, use_4bit: bool = False):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    tokenizer = AutoTokenizer.from_pretrained(
        adapter_path if adapter_path else model_id,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Left-padding is required for batched generation so all sequences
    # end at the same position and generation starts correctly.
    tokenizer.padding_side = "left"

    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        # fp16 — faster on Windows since it uses native CUDA matmul kernels
        # with no bitsandbytes dequantization overhead.
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )

    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()

    model.eval()
    return model, tokenizer


def generate_batch(model, tokenizer, prompts: list[str], max_new_tokens: int) -> list[str]:
    """
    Run greedy decoding on a list of prompts in a single forward pass.
    Returns one decoded string per prompt (newly generated tokens only).
    Recursively halves the batch on OOM rather than crashing.
    """
    chat_inputs = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in prompts
    ]

    inputs = tokenizer(
        chat_inputs,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    ).to(model.device)

    input_len = inputs["input_ids"].shape[1]

    try:
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(prompts) == 1:
            raise RuntimeError("OOM even on a single prompt — reduce max_new_tokens or input length.")
        mid = len(prompts) // 2
        print(f"\n[OOM] Batch of {len(prompts)} → splitting into {mid} + {len(prompts) - mid}")
        return (
            generate_batch(model, tokenizer, prompts[:mid], max_new_tokens) +
            generate_batch(model, tokenizer, prompts[mid:], max_new_tokens)
        )

    new_ids = output_ids[:, input_len:]
    return tokenizer.batch_decode(new_ids, skip_special_tokens=True)


def make_student_infer_fn(model, tokenizer, batch_size: int, max_new_tokens: int):
    """
    Returns an infer_fn(prompts: list[str]) -> list[str] that:
      - sorts prompts by length before batching to minimise padding waste,
      - calls generate_batch on each chunk,
      - restores the original ordering in the returned list,
      - clears the CUDA cache every 10 batches to avoid memory fragmentation.
    """
    def infer_fn(prompts: list[str]) -> list[str]:
        # Sort by prompt length so sequences in each batch are similar length,
        # reducing the padding tokens that each forward pass has to process.
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        sorted_prompts = [prompts[i] for i in order]

        sorted_outputs = []
        for batch_idx, start in enumerate(range(0, len(sorted_prompts), batch_size)):
            chunk = sorted_prompts[start : start + batch_size]
            sorted_outputs.extend(generate_batch(model, tokenizer, chunk, max_new_tokens))
            if batch_idx % 10 == 0:
                torch.cuda.empty_cache()

        # Invert the sort to restore original prompt order
        outputs = [""] * len(prompts)
        for sorted_pos, orig_pos in enumerate(order):
            outputs[orig_pos] = sorted_outputs[sorted_pos]
        return outputs

    return infer_fn


# ── Teacher inference (Claude Haiku via API) ───────────────────────────────────

def query_teacher_single(client, prompt: str, retries: int = 3) -> str:
    import anthropic

    for attempt in range(retries):
        try:
            msg = client.messages.create(
                model=TEACHER_MODEL,
                max_tokens=1024,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            return msg.content[0].text
        except anthropic.RateLimitError:
            wait = 2 ** attempt
            print(f"  [rate limit] waiting {wait}s...")
            time.sleep(wait)
        except anthropic.APIError as e:
            print(f"  [api error] {e}")
            if attempt == retries - 1:
                raise
    return ""


def make_teacher_infer_fn(client):
    """Teacher API has no batching; loop per prompt."""
    def infer_fn(prompts: list[str]) -> list[str]:
        return [query_teacher_single(client, p) for p in prompts]
    return infer_fn


# ── Benchmark runners ──────────────────────────────────────────────────────────

def run_gsm8k(infer_fn, batch_size: int, split: str = "test") -> dict:
    ds = load_dataset("openai/gsm8k", "main", split=split)

    questions, truths, prompts = [], [], []
    for row in ds:
        questions.append(row["question"])
        truths.append(extract_gsm8k_truth(row["answer"]))
        prompts.append(EVAL_PROMPT.format(question=row["question"]))

    # Run inference in batches with a single progress bar over batches
    outputs = []
    for i in tqdm(range(0, len(prompts), batch_size), desc="GSM8K"):
        chunk = prompts[i : i + batch_size]
        outputs.extend(infer_fn(chunk))

    correct = 0
    results = []
    for question, truth, output in zip(questions, truths, outputs):
        predicted = extract_predicted_answer(output)
        correct_flag = is_correct(predicted, truth)
        if correct_flag:
            correct += 1
        results.append({
            "question": question,
            "ground_truth": truth,
            "predicted": predicted,
            "output": output,
            "correct": correct_flag,
        })

    accuracy = correct / len(results) * 100
    print(f"GSM8K accuracy: {correct}/{len(results)} = {accuracy:.2f}%")
    return {"accuracy": accuracy, "correct": correct, "total": len(results), "samples": results}


def run_bbh(infer_fn, batch_size: int, tasks: list[str] = BBH_TASKS) -> dict:
    task_results = {}

    for task in tasks:
        try:
            ds = load_dataset("lukaemon/bbh", task, split="test")
        except Exception as e:
            print(f"  [warn] Could not load {task}: {e}")
            continue

        questions, truths, prompts = [], [], []
        for row in ds:
            questions.append(row["input"])
            truths.append(row["target"].strip())
            few_shot = row.get("few_shot", "")
            if few_shot:
                prompts.append(BBH_PROMPT.format(few_shot=few_shot, question=row["input"]))
            else:
                prompts.append(EVAL_PROMPT.format(question=row["input"]))

        outputs = []
        for i in tqdm(range(0, len(prompts), batch_size), desc=f"BBH/{task}"):
            chunk = prompts[i : i + batch_size]
            outputs.extend(infer_fn(chunk))

        correct = 0
        samples = []
        for question, truth, output in zip(questions, truths, outputs):
            predicted = extract_predicted_answer(output)
            correct_flag = is_correct(predicted, truth)
            if correct_flag:
                correct += 1
            samples.append({
                "question": question,
                "ground_truth": truth,
                "predicted": predicted,
                "output": output,
                "correct": correct_flag,
            })

        acc = correct / len(samples) * 100 if samples else 0.0
        print(f"BBH/{task}: {correct}/{len(samples)} = {acc:.2f}%")
        task_results[task] = {"accuracy": acc, "correct": correct, "total": len(samples), "samples": samples}

    if task_results:
        macro_avg = sum(v["accuracy"] for v in task_results.values()) / len(task_results)
        print(f"BBH macro-average: {macro_avg:.2f}%")
        task_results["macro_avg"] = macro_avg

    return task_results


# ── Config ─────────────────────────────────────────────────────────────────────

EVAL_DEFAULTS = {
    "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
    "adapter": None,
    "label": "baseline",
    "output": "results/baseline.json",
    "teacher": False,
    "api_key": None,
    "skip_gsm8k": False,
    "skip_bbh": False,
    "batch_size": 8,
    "max_new_tokens": 256,
    "use_4bit": False,  # False = fp16 (default for 1.5B); True = 4-bit NF4 (fallback if OOM)
}


def load_eval_config(yaml_path: str | None, cli_overrides: dict) -> dict:
    import yaml

    cfg = dict(EVAL_DEFAULTS)
    if yaml_path:
        with open(yaml_path) as f:
            cfg.update(yaml.safe_load(f))
    cfg.update({k: v for k, v in cli_overrides.items() if v is not None})
    return cfg


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    cfg = load_eval_config(args.config, {k: v for k, v in vars(args).items() if k != "config"})
    output_path = Path(cfg["output"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing results so partial runs (--skip_gsm8k / --skip_bbh) merge
    # into the same output file rather than overwriting it.
    if output_path.exists():
        with open(output_path) as f:
            results = json.load(f)
        print(f"[resume] Merging into existing results at {output_path}")
    else:
        results = {"label": cfg["label"]}

    if cfg["teacher"]:
        import anthropic
        api_key = cfg["api_key"] or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("Provide --api_key or set ANTHROPIC_API_KEY for teacher eval.")
        client = anthropic.Anthropic(api_key=api_key)
        infer_fn = make_teacher_infer_fn(client)
        # Teacher API is sequential; batch_size=1 keeps the progress bar meaningful
        batch_size = 1
        print("=== Teacher Upper Bound (Claude Haiku) ===")
    else:
        print(f"=== Evaluating: {cfg['label']} ===")
        print(f"Model:      {cfg['model_id']}")
        print(f"Adapter:    {cfg['adapter'] or 'none (baseline)'}")
        print(f"Batch size: {cfg['batch_size']}")
        model, tokenizer = load_student(cfg["model_id"], cfg["adapter"], cfg["use_4bit"])
        infer_fn = make_student_infer_fn(model, tokenizer, cfg["batch_size"], cfg["max_new_tokens"])
        batch_size = cfg["batch_size"]

    if not cfg["skip_gsm8k"]:
        results["gsm8k"] = run_gsm8k(infer_fn, batch_size)

    if not cfg["skip_bbh"]:
        results["bbh"] = run_bbh(infer_fn, batch_size)

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")

    gsm8k_acc = results.get("gsm8k", {}).get("accuracy", "—")
    bbh_avg = results.get("bbh", {}).get("macro_avg", "—")
    if isinstance(gsm8k_acc, float):
        gsm8k_acc = f"{gsm8k_acc:.2f}%"
    if isinstance(bbh_avg, float):
        bbh_avg = f"{bbh_avg:.2f}%"
    print(f"\n{'Label':<25} {'GSM8K':>10} {'BBH avg':>10}")
    print(f"{cfg['label']:<25} {gsm8k_acc:>10} {bbh_avg:>10}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate student or teacher on GSM8K and BBH.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML eval config file")
    parser.add_argument("--model_id", type=str, default=None)
    parser.add_argument("--adapter", type=str, default=None)
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--teacher", action="store_true", default=None)
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--skip_gsm8k", action="store_true", default=None)
    parser.add_argument("--skip_bbh", action="store_true", default=None)
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Prompts per generate() call (default: 8)")
    parser.add_argument("--max_new_tokens", type=int, default=None,
                        help="Max tokens to generate per response (default: 256)")
    return parser.parse_args()


if __name__ == "__main__":
    main()
