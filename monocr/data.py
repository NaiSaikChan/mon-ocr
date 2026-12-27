"""Images and labels -> model inputs, and batches that fit a memory budget."""

from __future__ import annotations

import copy
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image

EOS_ID = 2  # <|im_end|>: the model stops on this id
PAD_TO = 64  # few different sequence lengths: Metal compiles its kernels once per tensor shape


# --------------------------------------------------------------------------- images

def fitted_size(width: int, height: int, max_size=(3072, 2048), min_size=(1792, 28), grid=28) -> tuple[int, int]:
    """The size Surya resizes every image to before a request (surya/inference/util.py, Apache-2.0)."""
    if width <= 0 or height <= 0:
        return width, height
    ratio, pixels = width / height, width * height
    max_px, min_px = max_size[0] * max_size[1], min_size[0] * min_size[1]
    scale = (max_px / pixels) ** 0.5 if pixels > max_px else (min_px / pixels) ** 0.5 if pixels < min_px else 1.0
    w, h = max(1, round(width * scale / grid)), max(1, round(height * scale / grid))
    while w * h * grid * grid > max_px and (w > 1 or h > 1):
        if h == 1 or (w > 1 and abs((w - 1) / h - ratio) < abs(w / (h - 1) - ratio)):
            w -= 1
        else:
            h -= 1
    return w * grid, h * grid


def load_image(path: str | Path, up: float = 1.0) -> Image.Image:
    """`up` enlarges small page images first (see render_page.up_factor); below 1 it makes them smaller."""
    img = Image.open(path).convert("RGB")
    if up != 1:
        img = img.resize((round(img.width * up), round(img.height * up)), Image.Resampling.LANCZOS)
    size = fitted_size(*img.size)
    return img if img.size == size else img.resize(size, Image.Resampling.LANCZOS)


# --------------------------------------------------------------------------- records

def read_jsonl(path: Path, limit: int = 0) -> list[dict]:
    recs = [json.loads(l) for l in path.open(encoding="utf-8")]
    if limit and len(recs) > limit:
        recs = random.Random(0).sample(recs, limit)
    for r in recs:
        r["image_path"] = str(path.parent / r["image"])
        k = r.get("up", 1.0)
        w, h = fitted_size(round(r["size"][0] * k), round(r["size"][1] * k))
        r["tokens"] = w * h // 1024 + len(r["target"]) + 50  # 32x32 px per image token + label + prompt
    return recs


def plan_batches(recs: list[dict], batch: int, seed, tokens: int = 0) -> list[list[dict]]:
    """Batches of similar length in random order; the same seed gives the same plan (needed to resume).

    `batch` is the size for typical images; batches of long ones are smaller, so that the biggest batch
    needs about as much memory as the ones `bench` measured. With `tokens`, that is the budget of a batch
    and `batch` only limits the number of images.
    """
    rng = random.Random(seed)
    recs = recs[:]
    rng.shuffle(recs)
    budget = tokens or batch * token_quantile(recs)
    out = []
    for i in range(0, len(recs), 32 * batch):
        cur: list[dict] = []
        for r in sorted(recs[i:i + 32 * batch], key=lambda r: r["tokens"]):
            if cur and (len(cur) == batch or (len(cur) + 1) * r["tokens"] > budget):
                out.append(cur)
                cur = []
            cur.append(r)
        if cur:
            out.append(cur)
    rng.shuffle(out)
    return out


def token_quantile(recs: list[dict], q: float = 0.75) -> int:
    return sorted(r["tokens"] for r in recs)[int(q * (len(recs) - 1))]


# --------------------------------------------------------------------------- tensors

def prompt_text(processor, prompt: str) -> str:
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    return processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def encode(processor, rec: dict) -> dict:
    """Prompt (with image tokens) + target + eos; the loss counts target + eos only.

    The prompt goes through the processor as text (its <|im_end|> is spelled out, which is what the model
    was trained on); the target is tokenized alone and ends with the real eos id.
    """
    enc = processor(text=[prompt_text(processor, rec["prompt"])], images=[load_image(rec["image_path"], rec.get("up", 1.0))],
                    return_tensors="pt")
    target = processor.tokenizer(rec["target"], add_special_tokens=False).input_ids + [EOS_ID]
    target = torch.tensor(target, dtype=torch.long)
    prompt = enc["input_ids"][0]
    out = {"input_ids": torch.cat([prompt, target]), "n_prompt": len(prompt),
           "pixel_values": enc["pixel_values"], "image_grid_thw": enc["image_grid_thw"]}
    if "mm_token_type_ids" in enc:
        out["mm_token_type_ids"] = torch.cat([enc["mm_token_type_ids"][0], torch.zeros_like(target)])
    return out


def collate(items: list[dict], pad_id: int) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """(model inputs, flat positions whose next token is a label, those labels)."""
    n = max(len(b["input_ids"]) for b in items)
    n = -(-n // PAD_TO) * PAD_TO
    pad = lambda x, v: torch.nn.functional.pad(x, (0, n - len(x)), value=v)
    inputs = {"input_ids": torch.stack([pad(b["input_ids"], pad_id) for b in items]),
              "attention_mask": torch.stack([pad(torch.ones_like(b["input_ids"]), 0) for b in items]),
              "pixel_values": torch.cat([b["pixel_values"] for b in items]),
              "image_grid_thw": torch.cat([b["image_grid_thw"] for b in items])}
    if "mm_token_type_ids" in items[0]:
        inputs["mm_token_type_ids"] = torch.stack([pad(b["mm_token_type_ids"], 0) for b in items])
    where = torch.cat([torch.arange(b["n_prompt"] - 1, len(b["input_ids"]) - 1) + i * n for i, b in enumerate(items)])
    labels = torch.cat([b["input_ids"][b["n_prompt"]:] for b in items])
    return inputs, where, labels


def prefetch(batches: list[list[dict]], processor, depth: int = 4, threads: int = 1):
    """Prepare batches in background threads while the GPU works."""
    pad_id = processor.tokenizer.pad_token_id
    local, lock = threading.local(), threading.Lock()

    def make(recs):
        if not hasattr(local, "processor"):  # a processor is not safe to share between threads
            with lock:
                local.processor = copy.deepcopy(processor)
        return collate([encode(local.processor, r) for r in recs], pad_id)

    pool = ThreadPoolExecutor(threads)
    try:
        queue = [pool.submit(make, b) for b in batches[:depth]]
        for nxt in range(len(batches)):
            item = queue.pop(0).result()
            if nxt + depth < len(batches):
                queue.append(pool.submit(make, batches[nxt + depth]))
            yield item
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
