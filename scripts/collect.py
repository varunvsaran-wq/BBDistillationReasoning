"""
collect.py — Query Claude Haiku (teacher) on GSM8K/MATH/BBH questions
and save outputs as JSONL for student training.

Usage:
    python scripts/collect.py --dataset gsm8k --style cot --max_samples 2000 --output data/distilled/gsm8k_cot.jsonl
    python scripts/collect.py --dataset gsm8k --style direct --max_samples 2000 --output data/distilled/gsm8k_direct.jsonl
    python scripts/collect.py --dataset bbh --style cot --max_samples 500 --output data/distilled/bbh_cot.jsonl
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

import anthropic
from datasets import load_dataset
from tqdm import tqdm

# ── Teacher model ──────────────────────────────────────────────────────────────
TEACHER_MODEL = "claude-haiku-4-5"
TEACHER_TEMPERATURE = 0.2

# BBH tasks selected per design doc
BBH_TASKS = [
    "multistep_arithmetic_two",
    "logical_deduction_five_objects",
    "date_understanding",
    "tracking_shuffled_objects_three_objects",
    "word_sorting",
    "causal_judgement",
]

# ── Prompt templates ───────────────────────────────────────────────────────────

COT_PROMPT = (
    "Solve the following problem step by step. Show your reasoning clearly, "
    "then state your final answer on a new line as: \"Answer: <value>\"\n\n"
    "Problem: {question}"
)

DIRECT_PROMPT = (
    "Solve the following problem. State only your final answer with no explanation.\n"
    "Answer: <value>\n\n"
    "Problem: {question}"
)


# ── Answer extraction ──────────────────────────────────────────────────────────

def extract_gsm8k_ground_truth(answer_str: str) -> str:
    """GSM8K ground truth uses '#### N' format."""
    match = re.search(r"####\s*(.+)", answer_str)
    if match:
        return match.group(1).strip()
    return answer_str.strip()


def extract_teacher_answer(response_text: str) -> tuple[str, str]:
    """
    Returns (reasoning, answer) from a CoT response.
    For direct responses, reasoning is empty.
    """
    if "Answer:" in response_text:
        parts = response_text.split("Answer:")
        reasoning = parts[0].strip()
        answer = parts[-1].strip().split("\n")[0].strip()
        return reasoning, answer
    # Fallback: last number in output
    numbers = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", response_text)
    if numbers:
        return response_text.strip(), numbers[-1].replace(",", "")
    return response_text.strip(), ""


def normalize_answer(ans: str) -> str:
    ans = ans.strip().lower()
    ans = ans.replace(",", "")
    ans = ans.rstrip(".")
    return ans


def answers_match(predicted: str, ground_truth: str) -> bool:
    return normalize_answer(predicted) == normalize_answer(ground_truth)


# ── Dataset loaders ────────────────────────────────────────────────────────────

def load_gsm8k_questions(split: str = "train", max_samples: int | None = None):
    ds = load_dataset("openai/gsm8k", "main", split=split)
    records = []
    for i, row in enumerate(ds):
        if max_samples and i >= max_samples:
            break
        records.append({
            "id": f"gsm8k_{split}_{i:05d}",
            "source": "gsm8k",
            "question": row["question"],
            "ground_truth": extract_gsm8k_ground_truth(row["answer"]),
        })
    return records


def load_bbh_questions(max_samples_per_task: int | None = None):
    records = []
    for task in BBH_TASKS:
        try:
            ds = load_dataset("lukaemon/bbh", task, split="test")
        except Exception as e:
            print(f"  [warn] Could not load BBH task {task}: {e}")
            continue
        for i, row in enumerate(ds):
            if max_samples_per_task and i >= max_samples_per_task:
                break
            records.append({
                "id": f"bbh_{task}_{i:05d}",
                "source": f"bbh_{task}",
                "question": row["input"],
                "ground_truth": row["target"],
            })
    return records


# ── Teacher query ──────────────────────────────────────────────────────────────

def query_teacher(client: anthropic.Anthropic, prompt: str, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            message = client.messages.create(
                model=TEACHER_MODEL,
                max_tokens=1024,
                temperature=TEACHER_TEMPERATURE,
                messages=[{"role": "user", "content": prompt}],
            )
            return message.content[0].text
        except anthropic.RateLimitError:
            wait = 2 ** attempt
            print(f"  [rate limit] waiting {wait}s...")
            time.sleep(wait)
        except anthropic.APIError as e:
            print(f"  [api error] {e}")
            if attempt == retries - 1:
                raise
    return ""


# ── Main collection loop ───────────────────────────────────────────────────────

def collect(
    questions: list[dict],
    style: str,
    output_path: str,
    api_key: str,
    min_reasoning_tokens: int = 30,
):
    client = anthropic.Anthropic(api_key=api_key)
    prompt_template = COT_PROMPT if style == "cot" else DIRECT_PROMPT

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume from where we left off
    written_ids: set[str] = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                try:
                    written_ids.add(json.loads(line)["id"])
                except Exception:
                    pass
        print(f"Resuming — {len(written_ids)} records already written.")

    skipped_wrong = 0
    skipped_short = 0
    written = 0

    with open(out_path, "a") as f_out:
        for record in tqdm(questions, desc=f"Collecting ({style})"):
            if record["id"] in written_ids:
                continue

            prompt = prompt_template.format(question=record["question"])
            response = query_teacher(client, prompt)

            if not response:
                continue

            if style == "cot":
                reasoning, answer = extract_teacher_answer(response)
                # Drop degenerate CoT (too short)
                if len(reasoning.split()) < min_reasoning_tokens:
                    skipped_short += 1
                    continue
            else:
                reasoning = ""
                _, answer = extract_teacher_answer(response)

            correct = answers_match(answer, record["ground_truth"])

            if not correct:
                skipped_wrong += 1
                continue

            out_record = {
                "id": record["id"],
                "source": record["source"],
                "question": record["question"],
                "teacher_reasoning": reasoning,
                "teacher_answer": answer,
                "ground_truth": record["ground_truth"],
                "teacher_correct": correct,
            }
            f_out.write(json.dumps(out_record) + "\n")
            f_out.flush()
            written += 1

    print(f"\nDone. Written: {written} | Skipped (wrong): {skipped_wrong} | Skipped (short CoT): {skipped_short}")


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Collect teacher outputs for distillation.")
    parser.add_argument("--dataset", choices=["gsm8k", "bbh"], default="gsm8k")
    parser.add_argument("--style", choices=["cot", "direct"], default="cot",
                        help="cot = reasoning+answer (Style A), direct = answer only (Style B)")
    parser.add_argument("--split", default="train", help="Dataset split to use (gsm8k only)")
    parser.add_argument("--max_samples", type=int, default=3000)
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSONL path (auto-named if omitted)")
    parser.add_argument("--api_key", type=str, default=os.environ.get("ANTHROPIC_API_KEY"),
                        help="Anthropic API key (defaults to ANTHROPIC_API_KEY env var)")
    return parser.parse_args()


def main():
    args = parse_args()

    if not args.api_key:
        raise ValueError("Provide --api_key or set ANTHROPIC_API_KEY environment variable.")

    # Load questions
    print(f"Loading {args.dataset} questions...")
    if args.dataset == "gsm8k":
        questions = load_gsm8k_questions(split=args.split, max_samples=args.max_samples)
    elif args.dataset == "bbh":
        per_task = args.max_samples // len(BBH_TASKS) if args.max_samples else None
        questions = load_bbh_questions(max_samples_per_task=per_task)

    print(f"Loaded {len(questions)} questions.")

    # Auto-name output
    if args.output is None:
        args.output = f"data/distilled/{args.dataset}_{args.style}.jsonl"

    collect(
        questions=questions,
        style=args.style,
        output_path=args.output,
        api_key=args.api_key,
    )


if __name__ == "__main__":
    main()
