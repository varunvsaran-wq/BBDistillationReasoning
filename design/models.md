# Model Selection

## Teacher Model

The teacher is used **only through its text outputs** (black-box). No weights are needed
locally, so model size is not constrained by our GPU. We access it via API.

### Primary Choice: `claude-haiku-4-5` (Anthropic API)

| Property | Value |
|----------|-------|
| Access | Anthropic API (pay-per-token) |
| Reasoning quality | Strong on GSM8K and multistep tasks |
| Cost | Cheapest Anthropic model, very low cost for ~5K–10K samples |
| CoT behavior | Naturally produces step-by-step reasoning when prompted |

**Why Haiku over GPT-4o-mini or Gemini Flash?**
- Haiku is fast, cheap, and reliably produces well-structured reasoning traces
- Consistent output format makes parsing answers and traces easier
- Fits within a low-budget data collection run

### Backup Choice: `gemini-2.0-flash` (Google AI Studio API)
- Has a free tier, useful if Anthropic credits run low
- Quality is comparable on GSM8K-level tasks

---

## Student Model

The student must be fine-tunable locally under QLoRA on an RTX 4050 (8GB VRAM) or
a Colab T4 (15GB VRAM). Target range is **1B–3B parameters**.

### Primary Choice: `Qwen2.5-1.5B-Instruct` (HuggingFace)

| Property | Value |
|----------|-------|
| Parameters | 1.5B |
| Format | Instruction-tuned (chat template ready) |
| VRAM (4-bit QLoRA) | ~2–3GB — fits comfortably on RTX 4050 |
| Reasoning baseline | Moderate; enough headroom to measure improvement |
| License | Apache 2.0 |

**Why Qwen2.5-1.5B-Instruct?**
- Small enough to train multiple ablation runs on 8GB VRAM
- Instruction-tuned base means it already follows prompt structure
- Qwen2.5 series has strong per-parameter reasoning quality vs older 1B models

### Secondary Choice: `Qwen2.5-3B-Instruct`
- Step up if 1.5B results are inconclusive or ceiling is too low
- VRAM footprint in 4-bit: ~4–5GB, still fits on RTX 4050
- Gives a second data point on whether scale within the student matters

### If Colab T4 is available: `Qwen2.5-7B-Instruct`
- 7B in 4-bit QLoRA requires ~6–8GB VRAM, fits on T4 (15GB)
- Would allow a direct 1.5B vs 7B comparison of distillation effectiveness

---

## Comparison Matrix

| Model | Role | Param Count | VRAM (4-bit) | Access |
|-------|------|-------------|--------------|--------|
| claude-haiku-4-5 | Teacher | N/A (API) | N/A | Anthropic API |
| gemini-2.0-flash | Teacher backup | N/A (API) | N/A | Google AI Studio |
| Qwen2.5-1.5B-Instruct | Student (primary) | 1.5B | ~2–3GB | HuggingFace |
| Qwen2.5-3B-Instruct | Student (secondary) | 3B | ~4–5GB | HuggingFace |
| Qwen2.5-7B-Instruct | Student (if T4) | 7B | ~6–8GB | HuggingFace |
