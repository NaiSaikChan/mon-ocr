"""`./mon page`: read whole pages (one or more columns) into text, paragraph by paragraph."""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path

from PIL import Image

from .evaluate import PAGE_TOKENS, load, newest_stage
from .render_page import up_factor
from .text import BLOCK_PROMPT, clean_text, html_tables


def to_text(out: str) -> str:
    """Model output (HTML) -> plain text: a blank line between paragraphs, <br> as a line break, tables as `| a | b |`."""
    out = re.sub(r"<br\s*/?>", "\n", html_tables(out))
    return clean_text(html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"</(p|h\d|div|tr)>", "\n\n", out))))


def read_whole(model, processor, image: Image.Image) -> tuple[str, str]:
    """(answer as HTML, "" or what is wrong with it). A page that repeats itself or never ends is read again in two
    halves, as `./mon pdf` does. Reading the whole page again would give the same."""
    from .model import generate
    from .read_pdf import halves, without_show_through

    def read(im):
        a = generate(model, processor, [im], [BLOCK_PROMPT], PAGE_TOKENS, True)[0]
        return a["out"], "repeats itself" if a["loop"] else "is too long" if a["cut"] else ""

    out, bad = read(image)
    if bad:
        parts = halves(without_show_through(image))
        answers = [read(p) for p in parts] if len(parts) > 1 else []
        if answers and not any(wrong for _, wrong in answers):
            return "\n".join(text for text, _ in answers), ""
    return out, bad


def main(cfg: dict, images: list[str], out_dir: str, name: str | None):
    from .data import load_image
    from .feedback import note_source
    recs = []
    for p in images:
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                recs.append({"image_path": p, "up": up_factor(*im.size)})
        except Exception as e:
            sys.exit(f"❌ {p}: cannot open the image ({e})")
    name = name or newest_stage()
    if name in ("line", "paragraph"):
        print(f"⚠️  The {name} model was not trained on whole pages: expect many errors")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, processor, _ = load(cfg, name)
    for rec in recs:  # one at a time, so that each page is saved as soon as it is read
        raw, bad = read_whole(model, processor, load_image(rec["image_path"], rec["up"]))
        text = to_text(raw)
        dst = out / f"{Path(rec['image_path']).stem}.txt"
        dst.write_text(text + "\n", encoding="utf-8")
        note_source(dst, rec["image_path"], name)
        print(f"── {rec['image_path']}  →  {dst}\n{text}\n", flush=True)
        if bad:
            print(f"⚠️  The text {bad}: check this page\n")
