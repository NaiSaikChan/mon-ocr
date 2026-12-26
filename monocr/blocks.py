"""`./mon blocks`: find where each paragraph is on a page, so that `./mon feedback` can show the two side by side.

The model itself answers this: it was trained on Surya's layout question next to the reading one. The answer has a
box, a label and a rough number of characters for each block, but no text. `match` finds which paragraph belongs to
which box by comparing the two lists in reading order.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

from PIL import Image

from .config import WORK, rel, write_json
from .render_page import LAYOUT_PROMPT, up_factor

FOLDER = WORK / "blocks"
ENTRY = re.compile(r'"label":\s*"([^"]+)",\s*"bbox":\s*"(\d+) (\d+) (\d+) (\d+)",\s*"count":\s*(\d+)')
MAX_TOKENS = 2500
LONG = 350  # characters
NOT_FOUND = 0.25  # cost of a paragraph without a box, or a box without a paragraph
JOINED = 0.18  # cost of each paragraph or box beyond the first in one match


def image_id(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse(raw: str) -> list[dict]:
    """The model's answer -> [{"label", "box": [x0, y0, x1, y1] in thousandths of the page, "count"}]."""
    out = []
    for label, *numbers in ENTRY.findall(raw):
        x0, y0, x1, y1, count = map(int, numbers)
        if x0 < x1 <= 1000 and y0 < y1 <= 1000:
            out.append({"label": label, "box": [x0, y0, x1, y1], "count": count})
    return out


def known(sha: str) -> list[dict] | None:
    f = FOLDER / f"{sha}.json"
    return json.loads(f.read_text(encoding="utf-8"))["blocks"] if f.exists() else None


def sizes(blocks: list[dict], total: int) -> list[int]:
    """The number of characters in each block, when the page has `total` characters.

    The model counts short blocks well, but long ones badly: from about 350 on, it answers 420 or 2200 for almost any
    length. So the size of the box decides there, and wherever the box is far too large for the count.
    """
    area = lambda b: (b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1])
    density = total / max(1, sum(map(area, blocks)))
    by_area = [round(area(b) * density) for b in blocks]
    return [a if b["count"] >= LONG or a > LONG and a > 2 * b["count"] else b["count"] for a, b in zip(by_area, blocks)]


def match(lengths: list[int], counts: list[int]) -> list[list[int]]:
    """For each paragraph (by its length), the boxes it is printed in (by their character counts).

    Both lists are in reading order, so matches never cross. One box may hold several paragraphs, and one paragraph
    may continue in the next box, for example in the next column.
    """
    far = lambda a, b: abs(a - b) / (a + b + 20)
    steps = [(1, 1)] + [(k, 1) for k in range(2, 13)] + [(1, k) for k in range(2, 5)]
    n, m = len(lengths), len(counts)
    best = {(0, 0): (0.0, None)}
    for i in range(n + 1):
        for j in range(m + 1):
            ways = [best[i, j]] if (i, j) in best else []
            if i:
                ways.append((best[i - 1, j][0] + NOT_FOUND, (i - 1, j, False)))
            if j:
                ways.append((best[i, j - 1][0] + NOT_FOUND, (i, j - 1, False)))
            for a, b in steps:
                if a <= i and b <= j:
                    cost = far(sum(lengths[i - a:i]), sum(counts[j - b:j])) + JOINED * (a + b - 2)
                    ways.append((best[i - a, j - b][0] + cost, (i - a, j - b, True)))
            best[i, j] = min(ways, key=lambda w: w[0])
    out: list[list[int]] = [[] for _ in lengths]
    i, j = n, m
    while (i, j) != (0, 0):
        a, b, matched = best[i, j][1]
        if matched:
            for k in range(a, i):
                out[k] = list(range(b, j))
        i, j = a, b
    return out


def main(cfg: dict, images: list[Path], name: str | None):
    """Ask the model for the blocks of each page that has none yet."""
    from .evaluate import load, newest_stage
    from .model import read_images
    todo = {sha: p for p in images if known(sha := image_id(p)) is None}
    print(f"{len(images)} pages, {len(todo)} without blocks")
    if not todo:
        return
    name = name or newest_stage()
    model, processor, _ = load(cfg, name)
    start = time.time()
    for n, (sha, path) in enumerate(todo.items(), 1):  # saved one by one: stop and run again to continue
        with Image.open(path) as im:
            rec = {"image_path": str(path), "prompt": LAYOUT_PROMPT, "up": up_factor(*im.size)}
        found = parse(read_images(model, processor, [rec], 1, MAX_TOKENS)[0])
        write_json(FOLDER / f"{sha}.json", {"image": rel(path), "model": name, "blocks": found})
        left = (time.time() - start) / n * (len(todo) - n) / 60
        print(f"  {n}/{len(todo)}  {rel(path)}: {len(found)} blocks, about {left:.0f} min left", flush=True)
