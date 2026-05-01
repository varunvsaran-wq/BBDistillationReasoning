"""
judge.py — LLM-as-judge evaluation of student reasoning traces.

For each sampled GSM8K result, Claude judges the model output on four dimensions:
  - reasoning_present  : does the output show step-by-step working? (0/1)
  - reasoning_quality  : how logical and coherent are the steps? (1-5)
  - faithfulness       : does the style match teacher CoT (clear steps + Answer: tag)? (1-5)
  - format_correct     : does the output end with a clear "Answer: <value>"? (0/1)

Usage:
    python scripts/judge.py --results results/condition_c.json --n_samples 100
    python scripts/judge.py --results results/baseline.json --n_samples 100 --api_key sk-...

    # Judge all result files
    python scripts/judge.py --results results/baseline.json results/condition_a.json results/condition_b.json results/condition_c.json
"""

import argparse
import json
import os
import random
import time
from pathlib import Path


JUDGE_PROMPT = """You are evaluating the output of a language model on a math problem. Your job is to assess the quality of the model's reasoning process.

Problem: {question}
Correct answer: {ground_truth}

Model output:
{output}

Rate the model output on the following dimensions and respond with valid JSON only, no other text:

{{
  "reasoning_present": <0 or 1 — does the output show step-by-step working, not just a bare answer?>,
  "reasoning_quality": <1-5 — how logical, coherent, and correct are the reasoning steps? 1=incoherent/wrong, 5=clear and correct>,
  "faithfulness": <1-5 — does the output follow a teacher-like CoT style (clear numbered/structured steps, working shown, final answer stated)? 1=no structure at all, 5=well-structured CoT>,
  "format_correct": <0 or 1 — does the output include a final answer clearly stated as "Answer: <value>"?>,
  "comment": "<one sentence explaining your ratings, especially if something unusual>"
}}"""


def query_judge(client, question: str, ground_truth: str, output: str, retries: int = 3) -> dict | None:
    import anthropic

    prompt = JUDGE_PROMPT.format(
        question=question,
        ground_truth=ground_truth,
        output=output,
    )

    for attempt in range(retries):
        try:
            msg = client.messages.create(
                model="claude-haiku-4-5",
                max_tokens=256,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            text = msg.content[0].text.strip()
            start, end = text.find("{"), text.rfind("}") + 1
            if start != -1 and end > start:
                text = text[start:end]
            return json.loads(text)
        except anthropic.RateLimitError:
            wait = 2 ** attempt
            print(f"  [rate limit] waiting {wait}s...")
            time.sleep(wait)
        except (json.JSONDecodeError, anthropic.APIError) as e:
            print(f"  [warn] attempt {attempt + 1} failed: {e}")
            if attempt == retries - 1:
                return None
    return None


def judge_results(client, results_path: str, n_samples: int, seed: int) -> dict:
    with open(results_path) as f:
        data = json.load(f)

    label = data.get("label", Path(results_path).stem)
    gsm8k = data.get("gsm8k", {})
    samples = gsm8k.get("samples", [])

    if not samples:
        print(f"[warn] No GSM8K samples found in {results_path}")
        return {}

    rng = random.Random(seed)
    selected = rng.sample(samples, min(n_samples, len(samples)))

    print(f"\n=== Judging: {label} ({len(selected)} samples) ===")

    judged = []
    scores = {"reasoning_present": [], "reasoning_quality": [], "faithfulness": [], "format_correct": []}

    for i, sample in enumerate(selected):
        output = sample.get("output", "").strip()
        if not output:
            continue

        ratings = query_judge(
            client,
            question=sample["question"],
            ground_truth=sample["ground_truth"],
            output=output,
        )

        if ratings is None:
            print(f"  [{i+1}/{len(selected)}] SKIP — judge call failed")
            continue

        for key in scores:
            if key in ratings:
                scores[key].append(ratings[key])

        judged.append({
            "question": sample["question"],
            "ground_truth": sample["ground_truth"],
            "predicted": sample.get("predicted"),
            "correct": sample.get("correct"),
            "output": output,
            "ratings": ratings,
        })

        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(selected)}] done")

    averages = {k: sum(v) / len(v) for k, v in scores.items() if v}

    print(f"\nResults for {label}:")
    print(f"  reasoning_present : {averages.get('reasoning_present', 0):.2f}")
    print(f"  reasoning_quality : {averages.get('reasoning_quality', 0):.2f} / 5")
    print(f"  faithfulness      : {averages.get('faithfulness', 0):.2f} / 5")
    print(f"  format_correct    : {averages.get('format_correct', 0):.2f}")

    return {
        "label": label,
        "n_judged": len(judged),
        "averages": averages,
        "samples": judged,
    }


def main():
    parser = argparse.ArgumentParser(description="LLM-as-judge evaluation of reasoning traces.")
    parser.add_argument("--results", nargs="+", required=True, help="Path(s) to results JSON files")
    parser.add_argument("--n_samples", type=int, default=100, help="Samples to judge per file (default: 100)")
    parser.add_argument("--output_dir", type=str, default="results/judged", help="Directory to save judged output")
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import anthropic
    api_key = args.api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("Provide --api_key or set ANTHROPIC_API_KEY.")
    client = anthropic.Anthropic(api_key=api_key)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {}

    for results_path in args.results:
        judged = judge_results(client, results_path, args.n_samples, args.seed)
        if not judged:
            continue

        label = judged["label"]
        out_path = output_dir / f"{label}.json"
        with open(out_path, "w") as f:
            json.dump(judged, f, indent=2)
        print(f"Saved to {out_path}")

        summary[label] = judged["averages"]

    if len(summary) > 1:
        print(f"\n{'Label':<22} {'CoT%':>6} {'Quality':>8} {'Faithful':>9} {'Format%':>8}")
        print("─" * 58)
        for label, avg in summary.items():
            print(
                f"{label:<22}"
                f"{avg.get('reasoning_present', 0)*100:>6.1f}%"
                f"{avg.get('reasoning_quality', 0):>8.2f}"
                f"{avg.get('faithfulness', 0):>9.2f}"
                f"{avg.get('format_correct', 0)*100:>8.1f}%"
            )


if __name__ == "__main__":
    main()
