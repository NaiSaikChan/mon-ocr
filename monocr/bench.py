"""`./mon bench <stage>`: time real training steps on this machine and choose dtype, kernel and batch size."""

from __future__ import annotations

import sys
import time

import torch

from .config import IMAGES, bench_file, write_json
from .data import encode, collate, read_jsonl, token_quantile
from .model import (add_lora, free_memory, is_oom, load_base, load_processor, memory_gb, pick_device, to_device,
                    token_losses)
from .train import load_records, plan_steps

MEMORY_SHARE = 0.75  # leave room for macOS and other apps
WARMUP, TIMED = 2, 3


def sync(device: str):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def measure(model, opt, recs, processor, device) -> dict:
    """Seconds and memory of one training batch (first runs, which compile Metal kernels, not counted)."""
    free_memory(device)
    batch = to_device(collate([encode(processor, r) for r in recs], processor.tokenizer.pad_token_id), device)
    times, loss = [], None
    try:
        for i in range(WARMUP + TIMED):
            sync(device)
            t = time.time()
            loss = token_losses(model, *batch).mean()
            loss.backward()
            opt.step()  # learning rate 0: the weights, and so the loss, stay the same
            opt.zero_grad(set_to_none=True)
            sync(device)
            if i >= WARMUP:
                times.append(time.time() - t)
    except RuntimeError as e:
        opt.zero_grad(set_to_none=True)
        if not is_oom(e):
            raise
        return {"oom": True}
    gb, limit = memory_gb(device)
    return {"sec_per_image": min(times) / len(recs), "gb": gb, "loss": loss.item(),
            "fits": not limit or gb <= MEMORY_SHARE * limit}


def main(cfg: dict, stage: str):
    if not (IMAGES / stage / "train.jsonl").exists():
        sys.exit(f"Run ./mon render {stage} first")
    device = pick_device()
    if device == "cpu":
        print("⚠️  No GPU: measuring on the CPU")
    processor = load_processor(cfg)
    recs = read_jsonl(IMAGES / stage / "train.jsonl")
    # Images of the size that limits a batch (see data.plan_batches), so the memory measured is the memory needed.
    size = token_quantile(recs)
    typical = sorted(recs, key=lambda r: abs(r["tokens"] - size))
    results = []

    def session(dtype, kernel, batches):
        model = add_lora(load_base(cfg, {"dtype": dtype, "kernel": kernel}, device), cfg).train()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.0, weight_decay=0.0)
        for b in batches:
            r = {"dtype": dtype, "kernel": kernel, "batch": b, **measure(model, opt, typical[:b], processor, device)}
            results.append(r)
            print(f"  {dtype:<9} {kernel:<7} batch {b:<3}" + (" out of memory" if "oom" in r else
                  f" {r['sec_per_image']:.2f} s/image  loss {r['loss']:.3f}" + (f"  {r['gb']:.1f} GB" if r["gb"] else "")
                  + ("" if r["fits"] else "  (too much memory)")), flush=True)
            if not r.get("fits"):
                break
        del model, opt
        free_memory(device)

    first = 4 if stage == "line" else 1
    print(f"{stage}: {device}, {len(recs)} images, {size} tokens per image")
    for dtype in ("bfloat16", "float32"):
        for kernel in ("matmul", "torch"):
            session(dtype, kernel, [first])
    good = [r for r in results if r.get("fits")]
    if not good:
        sys.exit("❌ Not enough memory even for the smallest batch: close other apps and try again")
    # bfloat16 rounding may change the loss a little; a large difference means a broken computation.
    ref = next((r["loss"] for r in good if r["dtype"] == "float32"), good[0]["loss"])
    good = [r for r in good if abs(r["loss"] - ref) < 0.05 * ref + 0.05]
    best = min(good, key=lambda r: r["sec_per_image"])
    session(best["dtype"], best["kernel"], [b for b in (2, 4, 8, 16, 32)
                                             if first < b <= cfg[stage]["train"]["samples_per_step"]])

    good = [r for r in results if r.get("fits") and (r["dtype"], r["kernel"]) == (best["dtype"], best["kernel"])]
    fastest = min(r["sec_per_image"] for r in good)
    # The smallest batch within 5% of the fastest: less memory for the same speed.
    choice = min((r for r in good if r["sec_per_image"] <= 1.05 * fastest), key=lambda r: r["batch"])
    choice = {k: choice[k] for k in ("dtype", "kernel", "batch", "sec_per_image")}
    train, _, _ = load_records(cfg, stage)
    steps = plan_steps(train, choice["batch"], cfg[stage]["train"]["samples_per_step"], cfg[stage]["train"]["epochs"])
    images = [r for s in steps for b in s for r in b]
    hours = choice["sec_per_image"] * sum(r["tokens"] for r in images) / size / 3600
    write_json(bench_file(stage), {"device": device, "choice": choice, "hours": hours, "results": results})
    print(f"\n✅ Chosen: {choice['dtype']}, kernel {choice['kernel']}, batch {choice['batch']}\n"
          f"   About {hours:.1f} hours to train on {len(images)} images (validation not included)\n"
          f"   Too long? Lower train in [{stage}.render] of config.toml and run ./mon render {stage} again")
