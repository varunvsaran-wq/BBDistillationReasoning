# Libraries, Tools, and Environment

## Core ML Stack

| Library | Version | Purpose |
|---------|---------|---------|
| `transformers` | latest | Load and run HuggingFace models |
| `peft` | latest | QLoRA adapter training (LoraConfig, get_peft_model) |
| `bitsandbytes` | latest | 4-bit quantization (BitsAndBytesConfig) |
| `trl` | latest | SFTTrainer for supervised fine-tuning on chat-formatted data |
| `torch` | 2.x (CUDA) | GPU backend |
| `accelerate` | latest | Device placement, mixed precision, multi-GPU if needed |
| `datasets` | latest | Load GSM8K, BBH from HuggingFace Hub; also wraps custom JSONL |

## Data Collection

| Library | Purpose |
|---------|---------|
| `anthropic` | Python SDK for querying Claude (teacher) |
| `google-generativeai` | Backup: Gemini API |
| `datasets` | Pull source question sets from HuggingFace |
| `tqdm` | Progress bars during teacher query loops |

## Evaluation

| Library | Purpose |
|---------|---------|
| `evaluate` (HuggingFace) | Accuracy metric helpers |
| `lm-evaluation-harness` (EleutherAI) | Standard benchmark runner for GSM8K and BBH; handles prompt formatting and answer extraction automatically |
| `re` (stdlib) | Regex-based answer extraction when using custom eval loops |

## Experiment Tracking

| Tool | Purpose |
|------|---------|
| `wandb` | Log training loss, eval accuracy across runs and ablations |

Alternatively use `tensorboard` if offline; it ships with `transformers`.

## Environment

```
Python 3.10+
CUDA 12.x (for bitsandbytes 4-bit support)
```

### Recommended install order

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers peft bitsandbytes trl accelerate datasets evaluate
pip install anthropic tqdm wandb
# For standard benchmark eval:
pip install lm-eval
```

### Hardware Targets

| Environment | GPU | VRAM | Use |
|-------------|-----|------|-----|
| Local laptop | RTX 4050 | 8GB | 1.5B–3B student training |
| Google Colab | T4 | 15GB | 7B student (if needed), fast iteration |
| RunPod / Lightning AI | A10G / A100 | 24GB+ | Full run if local is too slow |

## Project File Layout (planned)

```
BBDistillationReasoning/
├── design/              # Planning docs (this folder)
├── data/
│   ├── raw/             # Source datasets (GSM8K questions, BBH questions)
│   └── distilled/       # Teacher-generated outputs (JSONL per strategy)
├── src/
│   ├── collect.py       # Query teacher and save outputs
│   ├── train.py         # QLoRA fine-tuning with SFTTrainer
│   └── evaluate.py      # Run benchmarks, extract answers, compute accuracy
├── configs/             # YAML configs per experiment run
└── results/             # Accuracy tables, sample outputs
```
