"""Read images with MLX, Apple's own library for the GPU of a Mac: about three times as fast as torch on an M4.

Reading only. Training stays in torch, and everything here gives the same kind of answers as `model.generate`, so the
commands do not have to know which of the two reads.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

from .config import WORK, rel
from .data import EOS_ID, prompt_text

FOLDER = WORK / "mlx"  # converted models. They can be deleted: the next reading makes them again
FORMAT = 1  # raise it when `convert` writes something else


def available() -> bool:
    return sys.platform == "darwin" and importlib.util.find_spec("mlx_vlm") is not None


def chosen(cfg: dict) -> bool:
    """Whether to read with MLX: `engine` in [read] of config.toml."""
    engine = cfg.get("read", {}).get("engine", "auto")
    if engine not in ("auto", "mlx", "torch"):
        sys.exit(f"❌ config.toml, [read]: engine is {engine!r}. Write auto, mlx or torch")
    if engine == "mlx" and not available():
        sys.exit("❌ MLX is not installed. Run ./setup.sh, or write engine = \"auto\" in [read] of config.toml")
    return engine != "torch" and available()


def signature(cfg: dict, adapter: Path | None, bits: int) -> str:
    """Changes with everything that the converted model depends on."""
    h = hashlib.sha256(json.dumps([FORMAT, cfg["model"]["base"], cfg["model"]["revision"], bits]).encode())
    if adapter:
        for f in ("adapter_config.json", "adapter_model.safetensors"):
            h.update((adapter / f).read_bytes())
    return h.hexdigest()[:16]


def convert(cfg: dict, adapter: Path | None, bits: int, out: Path):
    """Merge the adapter into Surya, and store the language model with `bits` bits a weight. The part that looks at the
    image stays as it is: it takes little time, and rounding it costs accuracy."""
    import mlx.core as mx
    import mlx.nn as nn
    import torch
    from mlx.utils import tree_flatten
    from mlx_vlm.utils import load_model

    from .model import add_lora, load_base
    print("Preparing the model for this Mac (only the first time, about a minute) ...", flush=True)
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model = load_base(cfg, {"dtype": "float32", "kernel": "torch"}, "cpu")
    if adapter:
        model = add_lora(model, cfg, adapter, train=False).merge_and_unload()
    model.to(torch.bfloat16).save_pretrained(tmp / "merged")
    del model
    net = load_model(tmp / "merged")
    net = net[0] if isinstance(net, tuple) else net
    if bits < 16:
        nn.quantize(net, group_size=64, bits=bits,
                    class_predicate=lambda path, m: hasattr(m, "to_quantized") and "vision" not in path)
    mx.save_safetensors(str(tmp / "model.safetensors"), dict(tree_flatten(net.parameters())), metadata={"format": "mlx"})
    shutil.copy(tmp / "merged" / "config.json", tmp / "config.json")
    shutil.rmtree(tmp / "merged")
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)


def load(cfg: dict, name: str, adapter: Path | None) -> "MlxModel":
    bits = cfg.get("read", {}).get("bits", 8)
    if bits not in (4, 8, 16):
        sys.exit(f"❌ config.toml, [read]: bits is {bits}. Write 4, 8 or 16")
    path = FOLDER / f"{name}-{signature(cfg, adapter, bits)}"
    if not (path / "model.safetensors").exists():
        convert(cfg, adapter, bits, path)
        for old in FOLDER.glob(f"{name}-*"):  # made from an earlier adapter of the same name
            if old != path and not old.name.endswith(".tmp"):
                shutil.rmtree(old, ignore_errors=True)
    return MlxModel(path, bits)


class MlxModel:
    """Takes the place of the torch model in `model.generate`."""

    device = SimpleNamespace(type="mlx")

    def __init__(self, path: Path, bits: int):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_vlm.models import qwen3_5
        config = json.loads((path / "config.json").read_text())
        self.net = qwen3_5.Model(qwen3_5.ModelConfig.from_dict(config))
        if bits < 16:
            nn.quantize(self.net, group_size=64, bits=bits,
                        class_predicate=lambda p, m: hasattr(m, "to_quantized") and "vision" not in p)
        self.net.load_weights(str(path / "model.safetensors"))
        self.net.eval()
        mx.eval(self.net.parameters())
        mx.set_cache_limit(2 << 30)
        self.name = rel(path)

    def eval(self):
        return self

    def first(self, processor, image, prompt: str):
        """Look at one image: (first token, state of the language model, shift of the positions after the image)."""
        import mlx.core as mx
        enc = processor(text=[prompt_text(processor, prompt)], images=[image], return_tensors="np")
        ids = mx.array(enc["input_ids"])
        seen = self.net.get_input_embeddings(ids, mx.array(enc["pixel_values"]), image_grid_thw=mx.array(enc["image_grid_thw"]))
        lm = self.net.language_model
        state = lm.make_cache()
        out = lm(ids, inputs_embeds=seen.inputs_embeds, cache=state, position_ids=seen.position_ids, rope_deltas=seen.rope_deltas)
        token = mx.argmax(out.logits[:, -1, :], -1)
        mx.eval(token, [layer.state for layer in state])
        return token, state, seen.rope_deltas.reshape(1, 1)

    def generate(self, processor, images: list, prompts: list[str], max_new_tokens: int, stop_loops: bool = False) -> list[dict]:
        """The images are looked at one by one, then all answers are written together. An answer that has ended leaves
        the batch, so the others get faster."""
        import mlx.core as mx

        from .model import repeats
        first = [self.first(processor, im, p) for im, p in zip(images, prompts, strict=True)]
        ids = [[] for _ in images]
        ended, loop = [False] * len(images), [False] * len(images)
        rows = list(range(len(images)))  # which image each row of the batch belongs to
        if len(images) == 1:
            token, state, shift = first[0]
        else:
            token, shift = (mx.concatenate([f[i] for f in first]) for i in (0, 2))
            state = [type(layers[0]).merge(list(layers)) for layers in zip(*(f[1] for f in first))]
        del first
        for step in range(1, max_new_tokens + 1):
            # The next token is started before this one is looked at, so that the GPU never waits.
            out = self.net.language_model(token[:, None], cache=state, rope_deltas=shift)
            following = mx.argmax(out.logits[:, -1, :], -1)
            mx.async_eval(following)
            keep = []
            for row, t in enumerate(token.tolist()):
                i = rows[row]
                if t == EOS_ID:
                    ended[i] = True
                    continue
                ids[i].append(t)
                if stop_loops and step > 450 and step % 50 == 0 and repeats(ids[i][-400:]):
                    loop[i] = True
                    continue
                keep.append(row)
            if not keep:
                break
            if len(keep) < len(rows):
                rows = [rows[row] for row in keep]
                index = mx.array(keep)
                following, shift = following[index], shift[index]
                for layer in state:
                    layer.filter(index)
            token = following
        decode = processor.tokenizer.decode
        return [{"out": decode(t, skip_special_tokens=False), "tokens": len(t), "loop": l, "cut": not e and not l}
                for t, e, l in zip(ids, ended, loop)]
