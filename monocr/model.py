"""Load Surya OCR 2.5 (with a LoRA adapter), compute the loss, and read images."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, StoppingCriteria
from transformers.utils import logging as hf_logging

from . import kernel as kernels
from .config import RUNS, rel
from .data import EOS_ID, load_image, prompt_text

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()
warnings.filterwarnings("ignore", message="Could not find a config file")

# Attention, linear attention and MLP projections of the language model / the vision encoder.
LM_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a",
              "out_proj", "gate_proj", "up_proj", "down_proj"]
VISION_TARGETS = ["qkv", "proj", "linear_fc1", "linear_fc2"]


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_processor(cfg: dict):
    return AutoProcessor.from_pretrained(cfg["model"]["base"], revision=cfg["model"]["revision"])


def load_base(cfg: dict, rt: dict, device: str):
    """The frozen base model. LoRA weights added later stay float32 whatever `dtype` is."""
    kernels.use(rt["kernel"])
    model = AutoModelForImageTextToText.from_pretrained(cfg["model"]["base"], revision=cfg["model"]["revision"],
                                                        dtype=getattr(torch, rt["dtype"]))
    return model.to(device)


def add_lora(model, cfg: dict, adapter: Path | None = None, train: bool = True):
    """A new LoRA adapter, or a saved one."""
    from peft import LoraConfig, PeftModel, get_peft_model
    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=train)
    else:
        lo = cfg["lora"]
        scope = r"model\.(language_model|visual)" if lo["vision"] else r"model\.language_model"
        names = "|".join(LM_TARGETS + (VISION_TARGETS if lo["vision"] else []))
        model = get_peft_model(model, LoraConfig(r=lo["r"], lora_alpha=lo["alpha"], lora_dropout=lo["dropout"],
                                                 target_modules=rf"{scope}\..*\.({names})$"))
    return model


def inner(model):
    """The Qwen3_5ForConditionalGeneration inside a PEFT wrapper."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def token_losses(model, inputs: dict, where: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross entropy of each label token.

    The 88k-way output layer runs only at label positions; running it for image and prompt tokens as
    well (the default) would take gigabytes that a Mac does not have to spare.
    """
    net = inner(model)
    hidden = net.model(**inputs, use_cache=False).last_hidden_state
    hidden = hidden.flatten(0, 1).index_select(0, where)
    return torch.nn.functional.cross_entropy(net.lm_head(hidden).float(), labels, reduction="none")


def to_device(batch, device: str):
    inputs, where, labels = batch
    return {k: v.to(device) for k, v in inputs.items()}, where.to(device), labels.to(device)


def repeats(tail: list[int]) -> bool:
    """True for the last 400 tokens of an answer that only repeats itself, with a period of at most 130."""
    return any(tail[k:] == tail[:-k] for k in range(1, 131))


class LoopStop(StoppingCriteria):
    """Ends an answer that only repeats itself."""

    def __init__(self, rows: int, pad: int):
        self.steps, self.hit, self.ended = 0, [False] * rows, {EOS_ID, pad}

    def __call__(self, ids, scores, **kwargs):
        self.steps += 1
        done = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
        if self.steps > 450 and self.steps % 50 == 0:
            for i, row in enumerate(ids[:, -400:].tolist()):
                # A finished row is filled up with padding, which repeats too.
                if not self.ended & set(row) and repeats(row):
                    done[i] = self.hit[i] = True
        return done


@torch.no_grad()
def generate(model, processor, images: list, prompts: list[str], max_new_tokens: int, stop_loops: bool = False) -> list[dict]:
    """Greedy answers for one batch: {"out", "tokens", "loop", "cut"}. cut: stopped at the length limit."""
    if not isinstance(model, torch.nn.Module):  # an MlxModel
        return model.generate(processor, images, prompts, max_new_tokens, stop_loops)
    tok = processor.tokenizer
    was_training, side = model.training, tok.padding_side
    model.eval()
    tok.padding_side = "left"
    stop = LoopStop(len(images), tok.pad_token_id)
    try:
        enc = processor(text=[prompt_text(processor, p) for p in prompts], images=images, return_tensors="pt",
                        padding=True).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True, eos_token_id=EOS_ID,
                             pad_token_id=tok.pad_token_id, stopping_criteria=[stop] if stop_loops else None)
    finally:
        tok.padding_side = side
        model.train(was_training)
    out = []
    for ids, loop in zip(gen[:, enc["input_ids"].shape[1]:].tolist(), stop.hit):
        ended = EOS_ID in ids
        ids = ids[:ids.index(EOS_ID)] if ended else [i for i in ids if i != tok.pad_token_id]
        out.append({"out": tok.decode(ids, skip_special_tokens=False), "tokens": len(ids), "loop": loop,
                    "cut": not ended and not loop})
    return out


def read_images(model, processor, recs: list[dict], batch: int, max_new_tokens: int, progress: bool = False) -> list[str]:
    """OCR output (HTML) for each record, greedy decoding, longest first so memory problems show at once."""
    order = sorted(range(len(recs)), key=lambda i: -recs[i].get("tokens", 0))
    outs: list[str] = [""] * len(recs)
    for start in range(0, len(order), batch):
        idx = order[start:start + batch]
        images = [load_image(recs[i]["image_path"], recs[i].get("up", 1.0)) for i in idx]
        for i, answer in zip(idx, generate(model, processor, images, [recs[i]["prompt"] for i in idx], max_new_tokens)):
            outs[i] = answer["out"]
        if progress:
            print(f"\r  {min(start + batch, len(order))}/{len(order)}", end="", flush=True)
    if progress:
        print()
    return outs


def free_memory(device: str):
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mlx":
        import mlx.core as mx
        mx.clear_cache()


def memory_gb(device: str) -> tuple[float, float]:
    """(GPU memory held now, limit macOS recommends)."""
    if device == "mps":
        return torch.mps.driver_allocated_memory() / 2**30, torch.mps.recommended_max_memory() / 2**30
    return 0.0, 0.0


def is_oom(e: BaseException) -> bool:
    text = str(e).lower()  # the other two are how MLX says it
    return isinstance(e, torch.OutOfMemoryError) or any(
        t in text for t in ("out of memory", "insufficient memory", "attempting to allocate"))


def best_adapter(stage: str) -> Path:
    path = RUNS / stage / "best"
    if not (path / "adapter_config.json").exists():
        sys.exit(f"❌ {rel(path)} does not exist yet: let `./mon train {stage}` finish first")
    return path
