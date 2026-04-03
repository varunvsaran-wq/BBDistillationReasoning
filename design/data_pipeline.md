# Data Collection Pipeline

## Overview

The teacher model is a black box — we send it questions and store its text responses.
We never touch its weights. The student is then trained on those responses.

All collected data is stored as JSONL with one record per question.

---

## Source Datasets (Questions Only)

We pull questions from existing benchmarks. The teacher generates the answers.

| Dataset | HuggingFace ID | Split to use | Question count |
|---------|---------------|--------------|----------------|
| GSM8K | `gsm8k` (`main`) | `train` | 7,473 (use all or sample 2K–3K for speed) |
| MATH (subset) | `lighteval/MATH` | `train` | Sample 1K–2K from `algebra` and `number_theory` categories |
| BBH | `lukaemon/bbh` | per-task splits | 27 tasks × ~250 examples; select 5–6 tasks |

We keep the **test splits untouched** — they are only ever used during evaluation,
never seen by the teacher query loop or the student during training.

---

## Prompt Formats Sent to Teacher

Two prompt styles are used depending on what we want to collect.

### Style A — Answer + Reasoning (Chain-of-Thought)

```
Solve the following problem step by step. Show your reasoning clearly,
then state your final answer on a new line as: "Answer: <value>"

Problem: {question}
```

This produces both a reasoning trace and a final answer in one response.
We parse them by splitting on "Answer:".

### Style B — Answer Only (Direct)

```
Solve the following problem. State only your final answer with no explanation.
Answer: <value>

Problem: {question}
```

This produces a clean final answer with no reasoning. Used to build the
answer-only training split (see training strategy doc).

---

## Collection Script Logic (`src/collect.py`)

```
for each question in source_dataset:
    1. Format prompt (Style A or B, depending on run flag)
    2. Call teacher API with low temperature (0.2) for consistency
    3. Parse response:
         - Extract reasoning trace (everything before "Answer:")
         - Extract final answer (text after "Answer:")
    4. Optionally verify answer against ground truth label (soft filter)
    5. Write record to output JSONL
```

### Output JSONL Schema

```json
{
  "id": "gsm8k_train_0042",
  "source": "gsm8k",
  "question": "Janet has 3 apples...",
  "teacher_reasoning": "First, I note that Janet...",
  "teacher_answer": "5",
  "ground_truth": "5",
  "teacher_correct": true
}
```

`teacher_correct` is set by comparing `teacher_answer` to `ground_truth` after
light normalization (strip whitespace, lowercase, handle "#### N" GSM8K format).

---

## Filtering

- **Correct-only filter:** Train only on examples where `teacher_correct == true`.
  Rationale: we do not want the student to imitate wrong reasoning.
- **Length filter:** Drop responses where `teacher_reasoning` is under 30 tokens
  (these are degenerate CoT outputs) when using Style A.
- **Approximate budget:** Targeting ~2,000–3,000 clean training examples to stay
  within API cost and training time limits.

---

## Dataset Splits

| Split | Source | Used for |
|-------|--------|---------|
| Train | GSM8K train + MATH train (teacher-generated) | Fine-tuning student |
| Val | Small held-out slice (~200 examples) from train sources | Monitor training loss |
| Test | GSM8K test (1,319 examples) + BBH test tasks | Final evaluation only |

The test set is **never touched** until evaluation. No teacher outputs are generated
for test questions.

---

## Estimated API Cost

Using `claude-haiku-4-5` at ~$0.25/M input tokens and ~$1.25/M output tokens:

| Scenario | Questions | Avg tokens/response | Approx cost |
|----------|-----------|---------------------|-------------|
| 2,000 CoT samples | 2,000 | ~300 output | ~$0.75 |
| 3,000 CoT samples | 3,000 | ~300 output | ~$1.13 |

Total data collection cost is expected to be under $5 for the full project.
