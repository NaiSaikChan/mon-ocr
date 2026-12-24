"""Mon OCR on a Mac: fine-tune Surya OCR 2.5 with LoRA on Apple's GPU (PyTorch MPS)."""

import os

# Must be set before torch is imported.
# Stop with an out-of-memory error instead of swapping to disk (swapping looks like a frozen Mac).
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.0")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.8")
# An operation Metal lacks runs on the CPU (with a warning) instead of failing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
