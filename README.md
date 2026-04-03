# Black-Box Distillation for Reasoning in Small Language Models

## Project Overview

This project investigates whether black-box knowledge distillation can transfer reasoning
ability from a large teacher model to a small student model, and how much of that transfer
survives on progressively harder reasoning benchmarks.

The teacher is treated purely as a black box — only its text outputs are used, no internal
weights or logits. The student is fine-tuned via QLoRA on the teacher's generated outputs.

## Research Question

> Can black-box distillation preserve reasoning performance in a small student model, and
> how much of that transfer remains effective on more complex reasoning tasks?

**Hypothesis:** Distillation will help on structured, shorter reasoning (GSM8K), but gains
will shrink on harder multistep tasks (BBH), suggesting answer imitation transfers more
easily than deep reasoning structure.

## Documents

| File | Purpose |
|------|---------|
| [design/models.md](design/models.md) | Teacher and student model selection and rationale |
| [design/stack.md](design/stack.md) | Libraries, tools, and environment setup |
| [design/data_pipeline.md](design/data_pipeline.md) | How prompts are gathered and teacher outputs are collected |
| [design/training_strategy.md](design/training_strategy.md) | Answer-only vs CoT vs combined fine-tuning strategies |
| [design/evaluation.md](design/evaluation.md) | Benchmark setup and metrics for GSM8K, MATH, and BBH |

## High-Level Pipeline

```
Reasoning Dataset
      │
      ▼
Prompt Teacher (black box API)
      │
      ├── Final Answer
      └── Reasoning Trace (CoT)
              │
              ▼
        Fine-tune Student (QLoRA, 4-bit)
              │
              ▼
        Evaluate on Benchmarks
        ├── GSM8K  (math, short reasoning)
        └── BBH    (multistep, complex reasoning)
```
