"""`./mon page`: read whole pages (one or more columns) into text, paragraph by paragraph."""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path

from PIL import Image

from .evaluate import PAGE_TOKENS, load, newest_stage
from .render_page import up_factor
from .text import BLOCK_PROMPT, normalize, tidy


def to_text(out: str) -> str:
    """Model output (HTML) -> plain text: a blank line between paragraphs, <br> as a line break."""
    out = re.sub(r"<br\s*/?>", "\n", out)
    out = tidy(html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"</(p|h\d|div|tr)>", "\n\n", out))))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(normalize(l) for l in out.splitlines())).strip()


def main(cfg: dict, images: list[str], out_dir: str, name: str | None):
    from .model import read_images
    recs = []
    for p in images:
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                recs.append({"image_path": p, "prompt": BLOCK_PROMPT, "up": up_factor(*im.size)})
        except Exception as e:
            sys.exit(f"❌ {p}: cannot open the image ({e})")
    name = name or newest_stage()
    if name in ("line", "paragraph"):
        print(f"⚠️  The {name} model was not trained on whole pages: expect many errors")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, processor, _ = load(cfg, name)
    for rec in recs:  # one at a time, so that each page is saved as soon as it is read
        raw = read_images(model, processor, [rec], 1, PAGE_TOKENS)[0]
        text = to_text(raw)
        dst = out / f"{Path(rec['image_path']).stem}.txt"
        dst.write_text(text + "\n", encoding="utf-8")
        print(f"── {rec['image_path']}  →  {dst}\n{text}\n", flush=True)
        if len(processor.tokenizer(raw)["input_ids"]) >= PAGE_TOKENS - 5:
            print("⚠️  Stopped at the length limit: the text may be cut off or repeated, so check this page\n")
