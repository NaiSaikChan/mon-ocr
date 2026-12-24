"""`./mon doctor`: is this Mac ready, and does its GPU compute the same as the CPU?"""

from __future__ import annotations

import os
import platform
import shutil
import sys

import torch

from .config import INPUT, ROOT, WORK, write_json
from .shaping import shaping_ok


def sample_record() -> dict:
    """One drawn line of Mon text, made without the other steps."""
    from PIL import Image, ImageDraw, ImageFont
    from .text import BLOCK_PROMPT, normalize, to_block_target
    text = normalize("အခိၚ်ဂှ် ဒှ်အာယုက်ကီုရ")
    font = ImageFont.truetype(str(next((INPUT / "fonts").glob("*.ttf"))), 40, layout_engine=ImageFont.Layout.RAQM)
    img = Image.new("RGB", (int(font.getlength(text)) + 40, 100), "white")
    ImageDraw.Draw(img).text((20, 10), text, font=font, fill="black")
    WORK.mkdir(exist_ok=True)
    img.save(WORK / "doctor.png")
    return {"id": "doctor", "image_path": str(WORK / "doctor.png"), "prompt": BLOCK_PROMPT,
            "target": to_block_target(text)}


def loss_and_grads(cfg, rt, device, batch):
    from .model import add_lora, free_memory, load_base, to_device, token_losses
    cfg = {**cfg, "lora": {**cfg["lora"], "dropout": 0.0}}
    torch.manual_seed(0)
    model = add_lora(load_base(cfg, rt, "cpu"), cfg)
    for name, p in model.named_parameters():  # LoRA B starts at 0, which would hide A's gradients
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=1e-3)
    model = model.to(device).train()
    loss = token_losses(model, *to_device(batch, device)).mean()
    loss.backward()
    grads = torch.cat([p.grad.flatten().cpu().double() for p in model.parameters() if p.requires_grad])
    loss = loss.item()
    del model
    free_memory(device)
    return loss, grads


def main(cfg: dict):
    problems = []

    def check(ok: bool, name: str, fix: str = ""):
        print(f"{'✅' if ok else '❌'} {name}" + ("" if ok or not fix else f"\n     → {fix}"), flush=True)
        if not ok:
            problems.append(name)

    mac = platform.system() == "Darwin"
    if mac:
        version = platform.mac_ver()[0]
        check(platform.machine() == "arm64", f"Apple Silicon ({platform.machine()})")
        check(int(version.split(".")[0]) >= 14, f"macOS {version}", "macOS 14 or newer is needed")
    else:
        print(f"⚠️  Not a Mac ({platform.system()}): not the main target")
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    free = shutil.disk_usage(ROOT).free / 2**30
    check(ram >= 15, f"RAM {ram:.0f} GB")
    check(free >= 15, f"{free:.0f} GB of free disk space", "free up about 15 GB")
    check(shaping_ok(), "stacked Mon letters can be shaped (Pillow raqm + FriBiDi)",
          "run brew install fribidi, and always start with ./mon")
    if mac:
        check(torch.backends.mps.is_available(), "Apple GPU (MPS) is available")
    if problems:
        sys.exit("\n❌ Fix the points above, then run ./mon doctor again")

    from .data import collate, encode
    from .model import load_processor, pick_device
    print("checking the model (downloads 1.4 GB the first time) ...", flush=True)
    processor = load_processor(cfg)
    batch = collate([encode(processor, sample_record())], processor.tokenizer.pad_token_id)
    ref_loss, ref = loss_and_grads(cfg, {"dtype": "float32", "kernel": "torch"}, "cpu", batch)
    device, usable = pick_device(), []
    for dtype in ("bfloat16", "float32"):
        for kernel in ("matmul", "torch"):
            if (device, dtype, kernel) == ("cpu", "float32", "torch"):
                continue
            try:
                loss, g = loss_and_grads(cfg, {"dtype": dtype, "kernel": kernel}, device, batch)
                cos = torch.nn.functional.cosine_similarity(g, ref, dim=0).item()
                ok = abs(loss - ref_loss) < 0.02 * ref_loss + 0.02 and cos > (0.999 if dtype == "float32" else 0.97)
                note = f"loss {loss:.3f} (CPU {ref_loss:.3f}), gradient similarity {cos:.4f}"
            except (RuntimeError, NotImplementedError, TypeError) as e:
                ok, note = False, str(e).splitlines()[0][:120]
            print(f"{'✅' if ok else '⚠️ '} {device} {dtype} {kernel}: {note}", flush=True)
            if ok:
                usable.append([dtype, kernel])
    if not usable:
        sys.exit("\n❌ The GPU does not compute the same as the CPU: please open an issue with this whole output")
    write_json(WORK / "doctor.json", {"device": device, "usable": usable, "torch": torch.__version__,
                                      "macos": platform.mac_ver()[0], "ram_gb": round(ram)})
    print("\n✅ Ready. Next step: ./mon text")
