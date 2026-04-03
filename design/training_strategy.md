# Training Strategy

## Goal

Run three fine-tuning experiments that differ only in **what supervision signal the student sees**.
Everything else (model, QLoRA config, dataset size, hyperparameters) is held constant so the
comparison is clean.

---

## The Three Conditions

### Condition A — Answer Only

The student is trained to reproduce only the teacher's final answer, with no reasoning.

**Training format (SFT chat template):**
```
User:   {question}
Assistant: {teacher_answer}
```

**What this tests:**  
Whether simple answer imitation is enough to improve benchmark scores.
This is the weakest distillation signal. If this alone moves the needle, it suggests
the baseline student was mostly failing from not knowing answer format or surface patterns.

---

### Condition B — Reasoning Trace Only

The student sees only the teacher's chain-of-thought steps, **not** the final answer line.
The "Answer: X" line is stripped before training.

**Training format:**
```
User:   {question}
Assistant: {teacher_reasoning}
```

**What this tests:**  
Whether imitating the reasoning process itself (independent of the correct answer) transfers
useful reasoning behavior. This is a more unusual setup — the student learns *how* to reason
without being explicitly rewarded for the right answer.

Hypothesis: this will perform worse than Condition C on accuracy, but qualitative analysis
of generated traces may show more structured reasoning steps.

---

### Condition C — Full Response (Reasoning + Answer)

The student sees the complete teacher output: reasoning trace followed by the final answer.

**Training format:**
```
User:   {question}
Assistant: {teacher_reasoning}
Answer: {teacher_answer}
```

**What this tests:**  
The standard distillation setup. The student learns both how to reason and what the answer
should be. This is expected to be the strongest condition.

---

## Comparison Summary

| Condition | Supervision Signal | Expected GSM8K | Expected BBH | Key Question |
|-----------|-------------------|---------------|--------------|--------------|
| A (Answer Only) | Final answer only | Moderate gain | Small/no gain | Does format imitation help? |
| B (Reasoning Only) | CoT trace, no answer | Small/unclear | Potentially surprising | Does process transfer without answer reward? |
| C (Full Response) | Reasoning + Answer | Largest gain | Moderate gain | How much does CoT matter on top of A? |
| Baseline (no fine-tune) | — | Reference | Reference | Where does the raw student start? |

The baseline (untuned student) is evaluated once and used as the shared reference for all
three conditions.

---

## QLoRA Configuration (shared across all conditions)

```python
# Quantization
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16
)

# LoRA
LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],  # adjust per model architecture
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
```

### SFTTrainer Hyperparameters

| Param | Value | Notes |
|-------|-------|-------|
| `num_train_epochs` | 3 | Short run; watch for overfitting on 2K samples |
| `per_device_train_batch_size` | 2 | Fits 8GB VRAM with gradient checkpointing |
| `gradient_accumulation_steps` | 8 | Effective batch size = 16 |
| `learning_rate` | 2e-4 | Standard for QLoRA |
| `lr_scheduler_type` | cosine | |
| `warmup_ratio` | 0.05 | |
| `max_seq_length` | 512 | Covers most GSM8K CoT responses |
| `bf16` | True | Requires Ampere+ GPU; fall back to fp16 on T4 |

---

## Controlling for Dataset Size

All three conditions train on the **same 2,000 questions** sampled from the collected data.
Condition A uses the answer field, Condition B uses the reasoning field, Condition C uses both.
This means any accuracy differences are attributable to the supervision signal, not the
amount of training data.

---

## What to Measure After Training

For each condition, run the full evaluation suite (see `evaluation.md`) and record:

1. **GSM8K test accuracy** — primary numeric result
2. **BBH subset accuracy** — tests generalization to harder tasks
3. **Qualitative trace analysis** — sample 20–30 outputs per condition and manually inspect
   whether the reasoning is coherent, structured, or degenerate (e.g. just restating the question)
4. **Training loss curves** — log to wandb; Condition B may show higher loss since it has
   no explicit answer supervision

---

## Expected Outcome and Analysis

If Condition C > Condition A > Condition B:
- The reasoning trace is helpful, but mainly because it also contains the answer signal.
- Reasoning *process* alone does not transfer much without the answer anchor.

If Condition C > Condition A ≈ Condition B:
- Reasoning trace and answer contribute roughly equally; format learning is not the main driver.

If Condition C ≈ Condition A >> Condition B:
- Most of the gain is from answer imitation; CoT adds marginal benefit.
- Strong evidence that black-box distillation at this scale is primarily answer-pattern learning.
