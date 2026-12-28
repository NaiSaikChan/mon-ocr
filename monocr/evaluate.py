"""`./mon eval`, `./mon ocr`, `./mon merge`."""

from __future__ import annotations

import base64
import html
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
from rapidfuzz.distance import Levenshtein

from .config import IMAGES, INPUT, REPORTS, RUNS, STAGES, rel, runtime, write_json
from .text import BLOCK_PROMPT, normalize, tidy, to_block_target

_TAG = re.compile(r"<[^>]+>")
PUBLISHED = "saikchan/surya-mon-ocr"
PAGE_TOKENS = 4600  # longest output for a whole page


def plain(s: str) -> str:
    """Text of a label or of the model's output, by the same spelling rules, so that these are not counted as errors."""
    s = re.sub(r"<br\s*/?>|</p>\s*<p>|</?t(?:able|r|d|h)\b[^>]*>", " ", s)
    return " ".join(normalize(html.unescape(_TAG.sub("", s))).split())


def score(preds: list[str], recs: list[dict]) -> dict:
    """CER: wrong, missing and extra characters per character of the true text. WER: the same for words."""
    ce = cn = we = wn = exact = 0
    for p, r in zip(preds, recs):
        hyp, ref = plain(p), plain(r["target"])
        ce += Levenshtein.distance(hyp, ref)
        cn += len(ref)
        we += Levenshtein.distance(hyp.split(), ref.split())
        wn += len(ref.split())
        exact += hyp == ref
    return {"cer": ce / max(cn, 1), "wer": we / max(wn, 1), "exact": exact / max(len(recs), 1), "n": len(recs)}


def confusions(preds: list[str], recs: list[dict]) -> Counter:
    """(true, read) character pairs; "" is a missing or an extra character."""
    out = Counter()
    for p, r in zip(preds, recs):
        hyp, ref = plain(p), plain(r["target"])
        for op, i, j in Levenshtein.editops(ref, hyp).as_list():
            out[("" if op == "insert" else ref[i], "" if op == "delete" else hyp[j])] += 1
    return out


def real_records() -> list[dict]:
    """input/real/NAME.png (or .jpg) with the true text in NAME.txt."""
    recs = []
    for img in sorted(p for p in (INPUT / "real").rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")):
        txt = img.with_suffix(".txt")
        if not txt.exists():
            print(f"  {img.name}: skipped, no {txt.name}")
            continue
        text = " ".join(normalize(l) for l in txt.read_text(encoding="utf-8-sig").splitlines() if l.strip())
        recs.append({"id": img.stem, "image_path": str(img), "prompt": BLOCK_PROMPT, "target": to_block_target(text)})
    if not recs:
        sys.exit("No pair of image (0001.png) and text (0001.txt) in input/real/ yet")
    return recs


def page_records(data: str) -> list[dict]:
    """"pages": input/pages/test/NAME.png (or .jpg) with the true text in NAME.txt, a blank line between paragraphs.
    "feedback": the corrected pages that `./mon feedback` kept for testing."""
    from . import feedback
    from .render_page import page_target, real_pages, up_factor
    pairs = feedback.pages("test") if data == "feedback" else [(i, page_target(t)) for i, t in real_pages("test")]
    recs = []
    for img, target in pairs:
        with Image.open(img) as im:
            up = up_factor(*im.size)
        recs.append({"id": img.stem, "image_path": str(img), "prompt": BLOCK_PROMPT, "target": target, "up": up})
    if not recs:
        sys.exit("No checked page for testing yet: every fifth page you check in ./mon feedback becomes one"
                 if data == "feedback" else "No pair of image (page1.png) and text (page1.txt) in input/pages/test/ yet")
    return recs


_SAME = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "`": "'", "—": "-", "–": "-", "−": "-", "|": None})  # | stands between the cells of a table in a text


def bare(s: str) -> str:
    """For whole pages: no spaces, one kind of quote and dash, one order of marks that look the same."""
    return "".join(tidy(plain(s)).translate(_SAME).split())


def read_pages(model, processor, recs: list[dict]) -> list[str]:
    from .data import load_image
    from .read_page import read_whole
    preds = []
    for r in recs:
        out, bad = read_whole(model, processor, load_image(r["image_path"], r["up"]))
        preds.append(out)
        print(f"  {len(preds)}/{len(recs)}  {r['id']}{': ' + bad if bad else ''}", flush=True)
    return preds


def newest_stage() -> str:
    done = [s for s in STAGES if (RUNS / s / "best").exists()]
    return done[-1] if done else "base"


def load(cfg: dict, name: str, fast: bool = False):
    """The model for reading. On a Mac this is an MlxModel, unless config.toml says `engine = "torch"`. For torch, `fast`
    means half precision with the adapter merged into the model: 1.6 times as fast on an M4, with as few errors."""
    from . import mlx_reader
    from .model import add_lora, best_adapter, load_base, load_processor, pick_device
    device = pick_device()
    if name == "published":  # the merged model from Hugging Face, for a computer without `runs/`
        cfg = {**cfg, "model": {**cfg["model"], "base": PUBLISHED, "revision": "main"}}
    rt = runtime(cfg, "line" if name in ("base", "published") else name)
    adapter = None if name in ("base", "published") else best_adapter(name)
    if mlx_reader.chosen(cfg):
        return mlx_reader.load(cfg, name, adapter), load_processor(cfg), rt
    if fast:
        rt = {**rt, "dtype": "bfloat16"}
    model = load_base(cfg, rt, device)
    if adapter:
        model = add_lora(model, cfg, adapter, train=False)
        if fast:
            model = model.merge_and_unload()
    return model.eval(), load_processor(cfg), rt


def write_page(path: Path, title: str, m: dict, rows: list[tuple[dict, str]], conf: Counter):
    """A page for a Mon reader: every wrong image with the true text and what the model read."""
    def diff(ref: str, hyp: str) -> str:
        parts = []
        for op in Levenshtein.opcodes(ref, hyp):
            t = html.escape(hyp[op.dest_start:op.dest_end])
            if op.tag == "equal":
                parts.append(t)
            else:
                gone = html.escape(ref[op.src_start:op.src_end])
                parts.append((f"<del>{gone}</del>" if gone else "") + (f"<ins>{t}</ins>" if t else ""))
        return "".join(parts)

    body = []
    for r, p in rows:
        kind = "png" if r["image_path"].lower().endswith("png") else "jpeg"
        data = base64.b64encode(Path(r["image_path"]).read_bytes()).decode()
        ref, hyp = plain(r["target"]), plain(p)
        body.append(f'<section><img src="data:image/{kind};base64,{data}"><p>{html.escape(ref)}</p>'
                    f'<p class="h">{diff(ref, hyp)}</p><small>{html.escape(r["id"])} {r.get("font", "")}</small></section>')
    show = lambda c: "␣" if c == " " else html.escape(c) or "∅"
    table = "".join(f"<tr><td>{show(a)}</td><td>{show(b)}</td><td>{n}</td></tr>" for (a, b), n in conf.most_common(30))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"""<!doctype html><meta charset="utf-8"><title>{title}</title>
<style>body{{font:18px/2 Pyidaungsu,Padauk,"Myanmar MN",sans-serif;max-width:1100px;margin:2em auto;padding:0 1em;
color:#111;background:#fff}}section{{border-top:1px solid #ccc;padding:1em 0}}img{{max-width:100%;border:1px solid #ddd}}
p{{margin:.2em 0}}del{{background:#ffd7d5;color:#a00}}ins{{background:#d4f5d4;color:#060;text-decoration:none}}
small{{color:#666}}td{{padding:0 1em;border-bottom:1px solid #eee}}</style>
<h2>{title}</h2><p>CER {m['cer']:.2%} · WER {m['wer']:.2%} · exact {m['exact']:.0%} · images {m['n']}</p>
<p>First line = true text. Second = what the model read (<del>true characters it missed or misread</del> <ins>what it wrote</ins>)</p>
<details><summary>Most frequent errors (true → read)</summary><table>{table}</table></details>
{''.join(body)}""", encoding="utf-8")


def main(cfg: dict, data: str, name: str | None, limit: int):
    from .data import read_jsonl
    from .model import read_images
    if name is None:
        name = newest_stage() if data in ("real", "pages", "feedback") else data
    if data == "real":
        from .render_page import real_lines
        trained = {str(p) for p, _ in real_lines(cfg["final"]["render"])}
        recs = [r for r in real_records() if r["image_path"] not in trained][: limit or None]
        if trained:
            print(f"{len(trained)} crops are left out: config.toml names them for training (real_lines)")
    elif data in ("pages", "feedback"):
        recs = page_records(data)[: limit or None]
    else:
        source = "page" if data == "final" else data  # both page stages are measured on the same test pages
        f = IMAGES / source / "test.jsonl"
        if not f.exists():
            sys.exit(f"Run ./mon render {source} first")
        recs = [r for r in read_jsonl(f) if r.get("task", "page") == "page"]
        recs = random.Random(0).sample(recs, limit) if limit and len(recs) > limit else recs
    model, processor, rt = load(cfg, name)
    whole = data in ("page", "final", "pages", "feedback")
    tokens = PAGE_TOKENS if whole else 256 if data == "line" else cfg["paragraph"]["train"]["max_new_tokens"]
    batch = 1 if whole else rt["batch"] if data == name or name == "base" and data == "line" else max(1, rt["batch"] // 4)
    print(f"{data} test: {len(recs)} images, model = {name}")
    if data in ("pages", "feedback"):  # as `./mon page` reads them
        preds = read_pages(model, processor, recs)
    else:
        preds = read_images(model, processor, recs, batch, tokens, progress=True)
    m, conf = score(preds, recs), confusions(preds, recs)
    print(f"CER {m['cer']:.2%}   WER {m['wer']:.2%}   exact {m['exact']:.0%}")
    if whole:
        wrong_chars = [Levenshtein.distance(bare(p), bare(r["target"])) for p, r in zip(preds, recs)]
        m["cer_no_spaces"] = sum(wrong_chars) / max(1, sum(len(bare(r["target"])) for r in recs))
        print(f"CER without spaces, quotes and dashes of any kind equal: {m['cer_no_spaces']:.2%}")
        if data in ("pages", "feedback"):
            for r, n in zip(recs, wrong_chars):
                print(f"  {r['id']:<16} {n / max(1, len(bare(r['target']))):.2%}")
    if data not in ("real", "pages", "feedback"):
        by_font = defaultdict(list)
        for p, r in zip(preds, recs):
            by_font[r["font"]].append((p, r))
        for font, pairs in sorted(by_font.items()):
            print(f"  {font:<16} CER {score(*map(list, zip(*pairs)))['cer']:.2%}  ({len(pairs)})")
    top = "  ".join(f"{a or '∅'}→{b or '∅'} {n}" for (a, b), n in conf.most_common(10))
    print(f"  most frequent errors: {top or '-'}")
    wrong = [(r, p) for p, r in zip(preds, recs) if plain(p) != plain(r["target"])]
    out = REPORTS / f"{data}_{name}"
    write_json(out.with_suffix(".json"), {**m, "data": data, "model": name, "samples": [
        {"id": r["id"], "ref": plain(r["target"]), "hyp": plain(p)} for p, r in zip(preds, recs)]})
    write_page(out.with_suffix(".html"), f"{data} — {name}", m, wrong[:150], conf)
    print(f"report: {rel(out.with_suffix('.html'))}  (view it in a browser: open {rel(out.with_suffix('.html'))})")


def ocr(cfg: dict, images: list[str], name: str | None):
    from .model import read_images
    for p in images:
        try:
            Image.open(p).verify()
        except Exception as e:
            sys.exit(f"❌ {p}: cannot open the image ({e})")
    model, processor, _ = load(cfg, name or newest_stage())
    recs = [{"image_path": p, "prompt": BLOCK_PROMPT} for p in images]
    for p, text in zip(images, read_images(model, processor, recs, 1, cfg["paragraph"]["train"]["max_new_tokens"])):
        print(f"{p}\n{plain(text)}\n")


def merge(cfg: dict, stage: str):
    """A plain Hugging Face checkpoint, usable without PEFT."""
    import torch
    from .model import add_lora, best_adapter, load_base, load_processor
    adapter = best_adapter(stage)
    model = load_base(cfg, {"dtype": "float32", "kernel": "torch"}, "cpu")
    model = add_lora(model, cfg, adapter, train=False).merge_and_unload().to(torch.bfloat16)
    out = RUNS / stage / "merged"
    model.save_pretrained(out)
    load_processor(cfg).save_pretrained(out)
    print(f"✅ {rel(out)}")
