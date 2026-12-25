"""`./mon train <stage>`: LoRA fine-tuning that can stop and continue at any time.

    runs/<stage>/last/   newest state (adapter, optimizer, step): the same command continues from here
    runs/<stage>/best/   adapter with the lowest CER on the validation images
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import signal
import sys
import time
from pathlib import Path

import torch

from .config import IMAGES, RUNS, rel, runtime
from .data import plan_batches, prefetch, read_jsonl
from .evaluate import score
from .model import (add_lora, best_adapter, free_memory, inner, is_oom, load_base, load_processor, memory_gb, pick_device,
                    read_images, to_device, token_losses)


def lr_factor(step: int, total: int, warmup: float = 0.03) -> float:
    ramp = max(1, int(total * warmup))
    if step < ramp:
        return (step + 1) / ramp
    return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (step - ramp) / max(1, total - ramp)))


def plan_steps(recs: list[dict], batch: int, per_step: int, epochs: float,
               tokens: int = 0) -> list[list[list[dict]]]:
    """Every optimizer step of the run as a list of batches. Same inputs, same plan."""
    steps = []
    for epoch in range(math.ceil(epochs)):
        cur, n = [], 0
        epoch_steps = []
        for b in plan_batches(recs, batch, f"epoch{epoch}", tokens):
            cur.append(b)
            n += len(b)
            if n >= per_step:
                epoch_steps.append(cur)
                cur, n = [], 0
        steps += epoch_steps[: round(len(epoch_steps) * min(1.0, epochs - epoch))]
    return steps


def save_adapter(model, path: Path, state: dict, opt=None):
    """Write next to the target, then swap, so a power cut never leaves half a checkpoint."""
    tmp = path.with_name(path.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    if opt is not None:
        torch.save(opt.state_dict(), tmp / "optimizer.pt")
    (tmp / "state.json").write_text(json.dumps(state, indent=2))
    old = path.with_name(path.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if path.exists():
        path.rename(old)
    tmp.rename(path)
    shutil.rmtree(old, ignore_errors=True)


def load_records(cfg: dict, stage: str) -> tuple[list[dict], list[dict], str]:
    files = [IMAGES / stage / "train.jsonl", IMAGES / stage / "val.jsonl"]
    if not all(f.exists() for f in files):
        sys.exit(f"No images yet: run ./mon render {stage} first")
    train = read_jsonl(files[0])
    val = [r for r in read_jsonl(files[1]) if r.get("task", "page") == "page"]  # whole pages only, for the page stages
    signature = hashlib.sha256(files[0].read_bytes())
    share = cfg[stage]["train"].get("extra_line_share", 0)
    extra_file = IMAGES / "line" / "train.jsonl"
    if share and extra_file.exists():  # keep reading single lines well
        train += read_jsonl(extra_file, limit=int(len(train) * share / (1 - share)))
        signature.update(extra_file.read_bytes())
    for name, n in cfg[stage]["train"].get("extra", {}).items():  # images of earlier stages, for the same reason
        f = IMAGES / name / "train.jsonl"
        if not f.exists():
            sys.exit(f"No {name} images yet: run ./mon render {name} first")
        train += read_jsonl(f, limit=n)
        signature.update(f"{name}{n}".encode() + f.read_bytes())
    return train, val, signature.hexdigest()


def main(cfg: dict, stage: str, restart: bool = False, max_steps: int = 0):
    tc, rt, out = cfg[stage]["train"], runtime(cfg, stage), RUNS / stage
    device = pick_device()
    if restart and out.exists():
        old = out.with_name(f"{stage}.old-{time.strftime('%Y%m%d-%H%M%S')}")
        out.rename(old)
        print(f"The old run is kept in {rel(old)}")
    last = out / "last"
    if not last.exists() and (out / "last.old").exists():  # stopped in the middle of the swap
        (out / "last.old").rename(last)

    train, val, signature = load_records(cfg, stage)
    # What the step plan and the weights depend on: a run can only continue with the same values.
    plan_key = {"data": signature, "batch": rt["batch"], "samples_per_step": tc["samples_per_step"],
                "epochs": tc["epochs"], "lora": cfg["lora"]}
    budget = tc.get("batch_tokens", 0)
    if budget:
        plan_key["batch_tokens"] = budget
    state = json.loads((last / "state.json").read_text()) if last.exists() else None
    if state and state["plan"] != plan_key:
        # A different batch size gives other batches; keep the one the run started with.
        changed = [k for k in plan_key if state["plan"].get(k) != plan_key[k]]
        if changed != ["batch"]:
            sys.exit(f"❌ {', '.join(changed)} changed since this training started. To start over: "
                     f"./mon train {stage} --restart")
        rt["batch"], plan_key = state["plan"]["batch"], state["plan"]
    steps = plan_steps(train, rt["batch"], tc["samples_per_step"], tc["epochs"], budget)
    if not steps:
        sys.exit("Too few images")
    if state and state["step"] >= len(steps):
        print(f"✅ {stage} training is already finished (best CER {state['best']:.2%})")
        return

    processor = load_processor(cfg)
    model = load_base(cfg, rt, device)
    if state:
        model = add_lora(model, cfg, last)
    elif tc.get("start_from"):
        model = add_lora(model, cfg, best_adapter(tc["start_from"]))
    else:
        torch.manual_seed(0)
        model = add_lora(model, cfg)
    if tc.get("checkpoint"):  # compute layers again in the backward pass: pages do not fit in 40 GB otherwise
        net = inner(model)
        net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for i, layer in enumerate(net.model.language_model.layers):
            if i % 4 == 0:  # keep every fourth layer in memory: faster, and still fits
                layer.gradient_checkpointing = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=0.0)
    step, best = 0, float("inf")
    if state:
        opt.load_state_dict(torch.load(last / "optimizer.pt", map_location=device, weights_only=True))
        step, best = state["step"], state["best"]
        print(f"▶️  continuing from step {step}")
    print(f"{stage}: {device} {rt['dtype']} kernel={rt['kernel']} batch={rt['batch']}  "
          f"{len(train)} images, {len(steps)} steps, {sum(p.numel() for p in params) / 1e6:.1f}M trainable weights")
    out.mkdir(parents=True, exist_ok=True)
    (out / "total.json").write_text(str(len(steps)))
    log = (out / "log.jsonl").open("a", encoding="utf-8")

    def record(**kw):
        log.write(json.dumps(kw) + "\n")
        log.flush()

    def snapshot():
        save_adapter(model, last, {"step": step, "best": best, "plan": plan_key}, opt)

    def validate():
        nonlocal best
        free_memory(device)
        preds = read_images(model, processor, val, tc.get("val_batch", max(1, rt["batch"])), tc["max_new_tokens"])
        m = score(preds, val)
        print(f"── step {step}: validation CER {m['cer']:.2%}  exact {m['exact']:.0%}", flush=True)
        record(step=step, val_cer=m["cer"], val_exact=m["exact"])
        if m["cer"] < best:
            best = m["cer"]
            save_adapter(model, out / "best", {"step": step, "cer": best})
        free_memory(device)

    stop = False

    def ask_stop(*_):
        """Ctrl-C: finish the current step, so weights, optimizer and step count stay in agreement."""
        nonlocal stop
        if stop:  # second time: stop at once and keep the last saved state
            raise KeyboardInterrupt
        stop = True
        print("\n⏸  Saving and stopping after this step (press Ctrl-C again to stop at once) ...", flush=True)

    signal.signal(signal.SIGINT, ask_stop)
    signal.signal(signal.SIGTERM, ask_stop)

    def run():
        nonlocal step
        if step == 0:
            validate()
        model.train()
        end = min(len(steps), max_steps) if max_steps else len(steps)
        todo = steps[step:end]
        ahead = {"depth": 16, "threads": min(8, os.cpu_count() or 1)} if device == "cuda" else {}
        stream = prefetch([b for s in todo for b in s], load_processor(cfg), **ahead)
        # Time and loss are averaged between printed lines.
        t0, seen, loss_sum, n_print, bad = time.time(), 0, 0.0, 0, 0
        for micro in todo:
            batches = [next(stream) for _ in micro]
            n_labels = sum(len(b[2]) for b in batches)
            for g in opt.param_groups:
                g["lr"] = tc["lr"] * lr_factor(step, len(steps))
            torch.manual_seed(step)  # dropout: a resumed run repeats what an uninterrupted one does
            loss = 0.0
            for b in batches:
                part = token_losses(model, *to_device(b, device)).sum() / n_labels
                part.backward()
                loss += part.detach()
            loss = float(loss)
            norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            if math.isfinite(loss) and math.isfinite(norm):
                opt.step()
                bad = 0
            else:
                bad += 1
                print(f"  step {step + 1}: loss {loss}, gradient {norm}: skipped")
                if bad == 5:
                    raise RuntimeError("loss is no longer a number: set dtype = \"float32\" in config.toml and continue")
            opt.zero_grad(set_to_none=True)
            step += 1
            seen += sum(map(len, micro))
            loss_sum, n_print = loss_sum + loss, n_print + 1
            if step % 10 == 0 or step == end:
                sec = (time.time() - t0) / n_print
                gb = memory_gb(device)[0]
                left = sec * (end - step)
                print(f"step {step}/{len(steps)}  loss {loss_sum / n_print:.3f}  {sec:.1f} s/step  "
                      f"{left / 3600:.1f} h left" + (f"  memory {gb:.1f} GB" if gb else ""), flush=True)
                record(step=step, loss=loss_sum / n_print, sec_per_step=round(sec, 2), gb=round(gb, 1))
                t0, loss_sum, n_print = time.time(), 0.0, 0
            pause = time.time()
            if step % tc["eval_every"] == 0 or step == len(steps):
                validate()
                model.train()
            if step % tc["save_every"] == 0 or step == end or stop:
                snapshot()
            if stop:
                return
            t0 += time.time() - pause  # not training time

    try:
        run()
    except KeyboardInterrupt:
        sys.exit(f"\nStopped. To continue from the last saved step: ./mon train {stage}")
    except RuntimeError as e:
        if is_oom(e):
            sys.exit(f"❌ Out of GPU memory (batch {rt['batch']}). Close other apps and run ./mon train {stage} again.\n"
                     f"   If it happens again, set "
                     + (f"batch_tokens = {budget // 2}" if budget else f"batch = {max(1, rt['batch'] // 2)}")
                     + f" in [{stage}.train] of config.toml "
                     f"and run with --restart.")
        raise
    if step >= len(steps):
        print(f"✅ Done. best validation CER {best:.2%}  ({rel(out / 'best')})\n   Next step: ./mon eval {stage}")
    else:
        print(f"Saved and stopped at step {step}. To continue: ./mon train {stage}")
