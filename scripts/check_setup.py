"""
check_setup.py — Diagnose whether bitsandbytes CUDA kernels are working correctly.

Run this before starting any training or evaluation to confirm the GPU is
being used for 4-bit operations and estimate real inference speed.

Usage:
    python scripts/check_setup.py
"""

import time
import sys


def section(title: str):
    print(f"\n{'─' * 55}")
    print(f"  {title}")
    print(f"{'─' * 55}")


# ── 1. PyTorch + CUDA ──────────────────────────────────────────────────────────

section("1. PyTorch + CUDA")

import torch

print(f"PyTorch version : {torch.__version__}")
print(f"CUDA available  : {torch.cuda.is_available()}")

if not torch.cuda.is_available():
    print("\n[FAIL] CUDA is not available. All inference will run on CPU.")
    print("       Check your PyTorch install — make sure you installed the CUDA build:")
    print("       pip install torch --index-url https://download.pytorch.org/whl/cu121")
    sys.exit(1)

print(f"CUDA version    : {torch.version.cuda}")
print(f"GPU             : {torch.cuda.get_device_name(0)}")
vram_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
vram_free  = torch.cuda.mem_get_info()[0] / 1024**3
print(f"VRAM total      : {vram_total:.1f} GB")
print(f"VRAM free       : {vram_free:.1f} GB")


# ── 2. bitsandbytes ────────────────────────────────────────────────────────────

section("2. bitsandbytes")

try:
    import bitsandbytes as bnb
    print(f"bitsandbytes version: {bnb.__version__}")
except ImportError:
    print("[FAIL] bitsandbytes not installed. Run: pip install bitsandbytes")
    sys.exit(1)

# Check that the CUDA backend loaded (not just CPU fallback)
try:
    cuda_specs = bnb.cuda_specs
    print(f"CUDA specs      : {cuda_specs}")
except Exception as e:
    print(f"[WARN] Could not read bnb.cuda_specs: {e}")

# Probe whether 4-bit CUDA kernels actually execute on GPU.
# Uses a small Linear4bit layer — the stable public API across all bnb versions.
print("\nProbing 4-bit kernel on GPU...")
try:
    layer = bnb.nn.Linear4bit(64, 64, bias=False, quant_type="nf4").cuda()
    # Calling .cuda() on Linear4bit doesn't quantize yet — need a forward pass
    layer = layer.to(torch.float16)
    x = torch.randn(1, 64, dtype=torch.float16, device="cuda")
    with torch.no_grad():
        out = layer(x)
    assert out.device.type == "cuda", "Output tensor landed on CPU!"
    print("[PASS] Linear4bit forward pass ran on GPU.")
except Exception as e:
    print(f"[FAIL] 4-bit kernel did not run on GPU: {e}")
    print("       bitsandbytes may be falling back to CPU kernels on this system.")


# ── 3. Generation speed — 4-bit vs fp16 ───────────────────────────────────────

section("3. Generation speed test (Qwen2.5-3B-Instruct)")

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
TEST_PROMPT = "Solve step by step: Janet has 3 apples and buys 5 more. How many does she have?"
WARMUP_TOKENS = 10
TIMED_TOKENS = 50

print(f"\nModel: {MODEL_ID}")
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ── 3a. 4-bit ──────────────────────────────────────────────────────────────────
print("\n[3a] Loading in 4-bit NF4...")
try:
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model_4bit = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model_4bit.eval()

    vram_after_4bit = (vram_total - torch.cuda.mem_get_info()[0] / 1024**3)
    print(f"VRAM used by 4-bit model: {vram_after_4bit:.1f} GB")

    # Check where the first parameter actually lives
    first_param_device = next(model_4bit.parameters()).device
    print(f"First parameter device  : {first_param_device}")

    inputs = tokenizer(TEST_PROMPT, return_tensors="pt").to("cuda")

    # Warmup
    with torch.no_grad():
        _ = model_4bit.generate(**inputs, max_new_tokens=WARMUP_TOKENS, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id)
    torch.cuda.synchronize()

    # Timed run
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model_4bit.generate(**inputs, max_new_tokens=TIMED_TOKENS, do_sample=False,
                                  pad_token_id=tokenizer.pad_token_id)
    torch.cuda.synchronize()
    elapsed_4bit = time.perf_counter() - t0

    tok_per_sec_4bit = TIMED_TOKENS / elapsed_4bit
    print(f"4-bit generation speed  : {tok_per_sec_4bit:.1f} tok/s")

    # Interpret the result
    if tok_per_sec_4bit < 5:
        print("[WARN] Very slow — bitsandbytes is likely running on CPU, not GPU.")
        print("       Expected range for RTX 4050 (GPU): 20–60 tok/s")
    elif tok_per_sec_4bit < 15:
        print("[WARN] Below expected range — partial CPU fallback likely.")
    else:
        print("[PASS] Speed looks consistent with GPU execution.")

    del model_4bit
    torch.cuda.empty_cache()

except Exception as e:
    tok_per_sec_4bit = 0
    print(f"[FAIL] 4-bit model load/generate failed: {e}")


# ── 3b. fp16 ───────────────────────────────────────────────────────────────────
print("\n[3b] Loading in fp16 (no bitsandbytes)...")
try:
    vram_free_now = torch.cuda.mem_get_info()[0] / 1024**3
    if vram_free_now < 3.5:
        print(f"[SKIP] Only {vram_free_now:.1f} GB VRAM free — 1.5B fp16 needs ~3.5 GB. Free VRAM first.")
    else:
        model_fp16 = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        model_fp16.eval()

        vram_after_fp16 = (vram_total - torch.cuda.mem_get_info()[0] / 1024**3)
        print(f"VRAM used by fp16 model : {vram_after_fp16:.1f} GB")

        inputs = tokenizer(TEST_PROMPT, return_tensors="pt").to("cuda")

        # Warmup
        with torch.no_grad():
            _ = model_fp16.generate(**inputs, max_new_tokens=WARMUP_TOKENS, do_sample=False,
                                    pad_token_id=tokenizer.pad_token_id)
        torch.cuda.synchronize()

        # Timed run
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model_fp16.generate(**inputs, max_new_tokens=TIMED_TOKENS, do_sample=False,
                                    pad_token_id=tokenizer.pad_token_id)
        torch.cuda.synchronize()
        elapsed_fp16 = time.perf_counter() - t0

        tok_per_sec_fp16 = TIMED_TOKENS / elapsed_fp16
        print(f"fp16 generation speed   : {tok_per_sec_fp16:.1f} tok/s")

        del model_fp16
        torch.cuda.empty_cache()

except Exception as e:
    tok_per_sec_fp16 = 0
    print(f"[FAIL] fp16 model load/generate failed: {e}")


# ── 4. Summary ─────────────────────────────────────────────────────────────────

section("4. Summary")

print(f"4-bit tok/s  : {tok_per_sec_4bit:.1f}")
try:
    print(f"fp16 tok/s   : {tok_per_sec_fp16:.1f}")
    if tok_per_sec_fp16 > tok_per_sec_4bit * 1.5:
        print("\n→ fp16 is meaningfully faster on this machine.")
        print("  Recommendation: switch evaluate.py and train.py to load_in_4bit=False,")
        print("  torch_dtype=torch.float16. The 3B model fits comfortably in ~6 GB VRAM.")
    else:
        print("\n→ 4-bit and fp16 are comparable. 4-bit saves VRAM with little speed cost.")
except NameError:
    pass

print("\nEstimated GSM8K eval time (1,319 examples, batch=8, 100 avg new tokens):")
for label, tps in [("4-bit", tok_per_sec_4bit), ("fp16", tok_per_sec_fp16 if 'tok_per_sec_fp16' in dir() else 0)]:
    if tps > 0:
        # batch=8 means 8 sequences generate in parallel; wall-clock tok/s ≈ tps (per-seq) * batch
        # conservative: assume 3x throughput gain from batching (not full 8x)
        batched_tps = tps * 3
        seconds = (1319 * 100) / batched_tps
        print(f"  {label:<6}: ~{seconds/60:.0f} minutes")
