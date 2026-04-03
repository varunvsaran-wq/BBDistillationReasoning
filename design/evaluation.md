# Evaluation Plan

## Evaluation Philosophy

Each condition (baseline, A, B, C) is evaluated identically. The student generates a
response for each test question using **greedy decoding** (temperature=0, do_sample=False)
for reproducibility. We then extract the predicted answer and compare to ground truth.

We also run the **teacher** on the test set once (without fine-tuning anything) to get an
upper-bound reference score.

---

## Benchmark 1 — GSM8K (Primary)

**What it tests:** Grade-school math word problems requiring 2–8 step arithmetic reasoning.
Each problem has a unique integer or decimal answer.

**Why it's the primary benchmark:**
- Short reasoning chains — well-suited to a 1.5B model
- Clean, unambiguous ground truth answers
- Standard benchmark; easy to compare against published numbers
- The training data is drawn from GSM8K train, so this tests in-distribution generalization

**Dataset:** `gsm8k` on HuggingFace, `test` split (1,319 examples).

**Prompt format at eval time:**
```
Solve the following problem step by step. Show your reasoning, then state your
final answer on a new line as: "Answer: <value>"

Problem: {question}
```
(Consistent with the training prompt format for Condition C/B; for Condition A we can
still use this format and extract whatever the model generates.)

**Answer extraction:**
1. Look for "Answer:" in the model output and extract the value after it.
2. Normalize: strip whitespace, remove commas in numbers, lowercase.
3. If no "Answer:" tag found, fall back to extracting the last number in the output.
4. GSM8K ground truth uses `#### N` format — extract N for comparison.

**Metric:** Exact match accuracy (%) on the full 1,319 test examples.

---

## Benchmark 2 — BBH Subset (Generalization Test)

**What it tests:** BIG-Bench Hard — tasks specifically chosen to be hard for LLMs and
require genuine multistep reasoning. Unlike GSM8K, these tasks were not seen during training.

**Why it's the generalization benchmark:**
- Out-of-distribution relative to the training data (GSM8K/MATH)
- Requires more complex reasoning: logical deduction, causal reasoning, tracking state
- Tests whether distillation effects *generalize* beyond the training task type

**Selected BBH Tasks (recommended 5–6 tasks):**

| Task | Reasoning type | Why selected |
|------|---------------|--------------|
| `multistep_arithmetic_two` | Numeric multistep | Closest to GSM8K; good bridge task |
| `logical_deduction_five_objects` | Logical ordering | Requires tracking constraints |
| `date_understanding` | Temporal reasoning | Structured but different from math |
| `tracking_shuffled_objects_three_objects` | State tracking | Requires maintaining mental state |
| `word_sorting` | Procedural/rule-following | Simple but tests instruction-following |
| `causal_judgement` | Causal reasoning | More abstract; likely hardest for small model |

Each BBH task has ~250 examples. We use all of them for each selected task.

**Dataset:** `lukaemon/bbh` on HuggingFace (individual task configs).

**Prompt format:** BBH tasks come with canonical few-shot prompts (3-shot).
Use those directly — do not zero-shot BBH, as it's designed for few-shot evaluation.

**Answer extraction:** BBH answers are typically a single letter (A/B/C...), a short phrase,
or a number. Extract the last answer-like token/phrase from model output. The
`lm-evaluation-harness` handles this automatically if using that route.

**Metric:** Accuracy (%) per task, then macro-average across selected tasks.

---

## Benchmark 3 — Teacher Upper Bound

Run the teacher model (`claude-haiku-4-5`) on both GSM8K test and BBH subset once,
using the same prompt formats. This gives the performance ceiling for distillation.

Store results in `results/teacher_baseline.json`.

---

## Evaluation using lm-evaluation-harness

`lm-eval` is the recommended path for standardized, reproducible benchmark numbers.

```bash
# GSM8K evaluation on a fine-tuned PEFT model
lm_eval \
  --model hf \
  --model_args pretrained=Qwen/Qwen2.5-1.5B-Instruct,peft=./checkpoints/condition_c \
  --tasks gsm8k \
  --num_fewshot 8 \
  --batch_size 4 \
  --output_path ./results/condition_c_gsm8k.json

# BBH tasks
lm_eval \
  --model hf \
  --model_args pretrained=Qwen/Qwen2.5-1.5B-Instruct,peft=./checkpoints/condition_c \
  --tasks bbh_multistep_arithmetic_two,bbh_logical_deduction_five_objects \
  --num_fewshot 3 \
  --batch_size 4 \
  --output_path ./results/condition_c_bbh.json
```

`lm-eval` handles prompt templating, answer extraction, and normalization for both
GSM8K and BBH out of the box.

---

## Results Table (Template)

Fill this in after running all conditions:

| Condition | GSM8K Acc (%) | BBH Avg Acc (%) | Notes |
|-----------|--------------|-----------------|-------|
| Baseline (no fine-tune) | | | Raw Qwen2.5-1.5B |
| A — Answer Only | | | |
| B — Reasoning Only | | | |
| C — Full Response | | | |
| Teacher (claude-haiku-4-5) | | | Upper bound |

---

## Qualitative Analysis

For each condition, sample 30 outputs from GSM8K test and categorize manually:

| Category | Description |
|----------|-------------|
| Correct + coherent CoT | Right answer, reasoning steps are logically sound |
| Correct + incoherent CoT | Right answer, reasoning is garbled or restates the question |
| Wrong + coherent CoT | Wrong answer despite structured reasoning (arithmetic error, etc.) |
| Wrong + no CoT | Model skips reasoning entirely |
| Format failure | Model doesn't produce "Answer:" tag, output is unparseable |

This breakdown helps distinguish whether the model learned *reasoning structure* or
just *answer patterns*, which is the central question of the project.
