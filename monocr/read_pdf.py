"""`./mon pdf`: read a whole book, page by page, without its running headers, footers and page numbers.

    output/books/NAME/page0001.txt   the text of each page
    output/books/NAME/page0001.jpg   the part of the page that was read, for `./mon feedback`
    output/books/NAME/pages.json     how each page went: a new start continues from here
    output/books/NAME.txt            all pages together

Every page is read as a picture. The text inside a PDF is only counted, never copied: old Mon fonts store other letters
than they show, and some Unicode books lose stacked letters. But the count shows when the model skipped something.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from rapidfuzz import fuzz

from . import margins
from .config import rel, write_json
from .render_page import PAGE_PX
from .text import BLOCK_PROMPT

CHUNK = 64  # pages that are prepared together: memory stays small, and pages of similar length can be paired
START, MOST = 4, 8  # pages at once. 12 was only 3% faster than 8 on an M4
FASTER, SLOWER = 1.05, 0.85
SWAP_MB = 1000  # growth of swap during one batch that means the memory is full
OFF = 0.04  # share of the characters that may differ from what the book's other pages lead to expect
ENOUGH = 8  # pages needed before that can be judged
COLUMN_GAP = 0.015


# --------------------------------------------------------------------------- the PDF (poppler)

def tool(*command) -> str:
    if not shutil.which(command[0]):
        sys.exit("❌ Reading a PDF needs poppler. Install it with: brew install poppler")
    done = subprocess.run([str(c) for c in command], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode:
        sys.exit(f"❌ {command[0]}: {done.stderr.strip()[-300:] or 'failed'}")
    return done.stdout


def page_sizes(pdf: Path) -> dict[int, tuple[float, float]]:
    count = re.search(r"^Pages:\s+(\d+)", tool("pdfinfo", pdf), re.M)
    out = tool("pdfinfo", "-f", 1, "-l", int(count[1]) if count else 1, pdf)
    return {int(n): (float(w), float(h)) for n, w, h in re.findall(r"^Page\s+(\d+) size:\s+([\d.]+) x ([\d.]+)", out, re.M)}


def chosen(text: str, last: int) -> list[int]:
    """"5", "1-30", "1-30,45" -> page numbers."""
    pages = set()
    for part in text.split(",") if text else [f"1-{last}"]:
        m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", part)
        if not m or not 1 <= int(m[1]) <= int(m[2] or m[1]) <= last:
            sys.exit(f"❌ --pages {part.strip()}: the book has pages 1 to {last}. Write for example --pages 1-30,45")
        pages.update(range(int(m[1]), int(m[2] or m[1]) + 1))
    return sorted(pages)


def small_pages(pdf: Path, first: int, last: int) -> dict[int, np.ndarray]:
    """Gray pictures, margins.HEIGHT pixels high, to find headers and footers."""
    with tempfile.TemporaryDirectory() as folder:
        tool("pdftoppm", "-f", first, "-l", last, "-scale-to", margins.HEIGHT, "-gray", pdf, Path(folder) / "p")
        out = {}
        for f in Path(folder).iterdir():
            with Image.open(f) as im:
                size = (max(1, round(im.width * margins.HEIGHT / im.height)), margins.HEIGHT)
                out[int(f.stem.rsplit("-", 1)[1])] = np.asarray(im.convert("L").resize(size))
        return out


def picture(pdf: Path, page: int, dpi: float) -> Image.Image:
    with tempfile.TemporaryDirectory() as folder:
        tool("pdftoppm", "-f", page, "-l", page, "-r", f"{dpi:.2f}", "-png", "-singlefile", pdf, Path(folder) / "p")
        with Image.open(Path(folder) / "p.png") as im:
            return im.convert("RGB")


def count_inside(pdf: Path, page: int, dpi: float, box: tuple[int, int, int, int]) -> int:
    """Characters that the PDF itself holds in this part of the page (in pixels)."""
    x0, y0, x1, y1 = box
    return letters(tool("pdftotext", "-f", page, "-l", page, "-r", f"{dpi:.2f}", "-x", x0, "-y", y0, "-W", x1 - x0,
                        "-H", y1 - y0, pdf, "-"))


def letters(text: str) -> int:
    return len(re.sub(r"\s", "", text))


# --------------------------------------------------------------------------- speed

def swap_mb() -> float:
    if sys.platform != "darwin":
        return 0.0
    m = re.search(r"used = ([\d.]+)M", subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout)
    return float(m[1]) if m else 0.0


class Pace:
    """How many pages to read at once. Starts small, and follows what this computer really manages."""

    def __init__(self):
        self.size, self.most, self.rates = START, MOST, {}

    def shrink(self):
        """Go down, and do not come back: the memory was full or it became slower."""
        self.size = self.most = max(1, self.size // 2)

    def note(self, pages: int, tokens: int, seconds: float, swap: float):
        if pages < self.size or not tokens:  # the last few pages say nothing about the speed
            return
        rate = self.rates[self.size] = tokens / max(seconds, 1e-6)
        smaller = self.rates.get(self.size // 2)
        if swap > SWAP_MB or smaller and rate < SLOWER * smaller:
            self.shrink()
        elif self.size < self.most and (not smaller or rate >= FASTER * smaller):
            self.size = min(self.most, self.size * 2)


class Reader:
    """Reads any number of pictures, `pace` at a time."""

    def __init__(self, cfg: dict, name: str):
        from .evaluate import load
        self.model, self.processor, _ = load(cfg, name, fast=True)
        self.pace = Pace()

    def batches(self, images: list[Image.Image]):
        """Yields (index of the first picture, answers) after each batch."""
        from .evaluate import PAGE_TOKENS
        from .model import free_memory, generate, is_oom
        from .read_page import to_text
        at = 0
        while at < len(images):
            group = images[at:at + self.pace.size]
            swap, start = swap_mb(), time.time()
            try:
                answers = generate(self.model, self.processor, group, [BLOCK_PROMPT] * len(group), PAGE_TOKENS, True)
            except RuntimeError as e:
                if not is_oom(e) or len(group) == 1:
                    raise
                answers = None
            if answers is None:  # outside of `except`, which would keep the tensors of the failed batch alive
                self.pace.shrink()
                free_memory(self.model.device.type)
                print(f"  memory is full: {self.pace.size} pages at once from now on", flush=True)
                continue
            self.pace.note(len(group), sum(a["tokens"] for a in answers), time.time() - start, swap_mb() - swap)
            free_memory(self.model.device.type)
            yield at, [{"text": to_text(a["out"]), "bad": "repeats" if a["loop"] else "too long" if a["cut"] else ""}
                       for a in answers]
            at += len(group)

    def layout(self, images: list[Image.Image]) -> list[str]:
        """Where the blocks of each page are, as the model writes it (see blocks.parse)."""
        from .blocks import MAX_TOKENS
        from .model import free_memory, generate
        from .render_page import LAYOUT_PROMPT
        answers = generate(self.model, self.processor, images, [LAYOUT_PROMPT] * len(images), MAX_TOKENS, True)
        free_memory(self.model.device.type)
        return [a["out"] for a in answers]

    def read(self, images: list[Image.Image]) -> list[dict]:
        return [a for _, answers in self.batches(images) for a in answers]


# --------------------------------------------------------------------------- checking and reading again

def expected(records: dict[int, dict]) -> float | None:
    """Characters read for each one that the PDF holds, or None when the PDF has no text that can be compared."""
    ratios = [r["read"] / r["inside"] for r in records.values()
              if r["status"] == "read" and r.get("inside", 0) >= 200 and not r["bad"]]
    if len(ratios) < ENOUGH:
        return None
    middle = statistics.median(ratios)
    usual = statistics.median(abs(r / middle - 1) for r in ratios)
    return middle if usual <= OFF / 2 else None  # a hidden text of poor quality varies from page to page


def distance(record: dict, usual: float | None) -> float:
    """How far the number of characters is from what is expected, or 0 when that is not known."""
    if usual is None or record.get("inside", 0) < 200:
        return 0.0
    return abs(record["read"] / (record["inside"] * usual) - 1)


def without_show_through(im: Image.Image) -> Image.Image:
    """Paper and the print that shines through from its other side become white. It is paler than the print in front."""
    gray = np.asarray(im.convert("L"), dtype=np.float32)
    paper, black = float(np.median(gray)), float(np.percentile(gray, 1))
    if paper - black < 40:  # an almost empty page
        return im
    clear = np.clip((gray - black) / ((paper - black) * 0.55), 0, 1) * 255
    return Image.fromarray(clear.astype(np.uint8)).convert("RGB")


def halves(im: Image.Image) -> list[Image.Image]:
    """The page in two parts: its two columns if it has them, else top and bottom, cut where nothing is printed."""
    dark = margins.ink(np.asarray(im.convert("L")))
    height, width = dark.shape
    rows = np.flatnonzero(dark.any(1))
    if not len(rows):
        return [im]
    inside = dark[rows[0]:rows[-1] + 1]
    gaps = [(b - a, (a + b) // 2) for a, b in margins.runs(inside[:, int(width * 0.4):int(width * 0.6)].mean(0) < 0.003, 0)]
    if gaps and max(gaps)[0] >= width * COLUMN_GAP:
        cut = int(width * 0.4) + max(gaps)[1]
        return [im.crop((0, 0, cut, height)), im.crop((cut, 0, width, height))]
    first = rows[0] + int(len(inside) * 0.35)
    gaps = [(b - a, (a + b) // 2) for a, b in margins.runs(~dark[first:rows[0] + int(len(inside) * 0.65)].any(1), 0)]
    if not gaps:
        return [im]
    cut = first + max(gaps)[1]
    return [im.crop((0, 0, width, cut)), im.crop((0, cut, width, height))]


# --------------------------------------------------------------------------- headers that are still in the text

NUMBER = re.compile(r"[\s\-–—_.,()\[\]|/]*[0-9\u1040-\u1049]{1,4}[\s\-–—_.,()\[\]|/]*")
DIGITS = re.compile(r"[\d\u1040-\u1049\s]+")


def without_running_lines(texts: dict[int, str], more: list[str] = (), clean: dict[int, tuple[bool, bool]] = {},
                          ) -> tuple[dict[int, str], dict[int, list[str]]]:
    """Leave out page numbers, and first or last lines that come back on other pages. Returns (texts, what was left out).

    For pages where the picture did not show it, and for pages that a person corrected. `more` has other texts of the
    same book to compare with. `clean` tells for a page whether its header and its footer were already cut off: what
    stands there now is text.
    """
    def edges(text: str, top: bool) -> list[str]:
        lines = [l for l in text.split("\n") if l.strip()]
        return (lines[:2] if top else lines[::-1][:2])

    plain = lambda l: DIGITS.sub("", l)
    known = {top: {n: edges(t, top) for n, t in [*texts.items(), *enumerate(more, -len(more))]} for top in (True, False)}

    def running(n: int, line: str, top: bool) -> bool:
        if NUMBER.fullmatch(line):
            return True
        mine = plain(line)
        if not 5 <= len(mine) <= 90:
            return False
        near = [m for m in known[top] if m != n and (m < 0 or abs(m - n) <= margins.NEAR)]
        return sum(any(fuzz.ratio(mine, plain(l)) >= 85 for l in known[top][m]) for m in near) >= 2

    out, gone = {}, {}
    for n, text in texts.items():
        for top, already in zip((True, False), clean.get(n, (False, False))):
            for _ in range(0 if already else 2):
                line = next(iter(edges(text, top)), None)
                if line is None or not running(n, line, top):
                    break
                gone.setdefault(n, []).append(line)
                i = text.find(line) if top else text.rfind(line)
                text = (text[i + len(line):] if top else text[:i]).strip()
        out[n] = text
    return out, gone


# --------------------------------------------------------------------------- pages that a person has corrected

def corrected(book: str) -> dict[int, dict]:
    """Checked pages of this book from `./mon feedback`: page number -> entry."""
    from .feedback import entries
    out = {}
    for e in entries():
        m = re.fullmatch(rf"{re.escape(book)}/page(\d+)", e["name"])
        if m and e["status"] == "checked" and e["updated"] > out.get(int(m[1]), {"updated": ""})["updated"]:
            out[int(m[1])] = e
    return out


def same_picture(entry: dict, small: np.ndarray, cut: tuple[float, float]) -> bool:
    """Whether the corrected page is this one, in case another book has the same name. Whole pages and cut ones count."""
    from .feedback import FOLDER
    f = FOLDER / entry["image"]
    if not f.exists():
        return False
    size = (60, 90)
    with Image.open(f) as im:
        there = np.asarray(im.convert("L").resize(size, Image.Resampling.BOX), dtype=float)
    height = small.shape[0]
    for part in (small, small[int(cut[0] * height):max(1, int(cut[1] * height))]):
        here = np.asarray(Image.fromarray(part).resize(size, Image.Resampling.BOX), dtype=float)
        if here.std() and there.std() and np.corrcoef(here.ravel(), there.ravel())[0, 1] > 0.8:
            return True
    return False


# --------------------------------------------------------------------------- the command

def main(cfg: dict, pdf: Path, pages: str, out_dir: str, name: str | None, again: bool, whole: bool):
    from .evaluate import newest_stage
    if not pdf.is_file():
        sys.exit(f"❌ {pdf}: no such file")
    sizes = page_sizes(pdf)
    wanted = chosen(pages, len(sizes))
    folder = Path(out_dir) / pdf.stem
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "pages.json"
    records = {int(k): v for k, v in json.loads(log.read_text(encoding="utf-8")).items()} if log.exists() else {}
    by_hand = corrected(pdf.stem)
    new_corrections = {n for n, e in by_hand.items() if records.get(n, {}).get("correction") != e["updated"]}
    done = lambda n: n in records and (folder / f"page{n:04d}.txt").exists() and n not in new_corrections
    todo = [n for n in wanted if again or not done(n)]
    print(f"{pdf.name}: {len(sizes)} pages, {len(wanted)} wanted, {len(wanted) - len(todo)} already read")
    job = Job(cfg, pdf, sizes, folder, log, records, by_hand, name or newest_stage(), whole, len(todo))
    try:
        for at in range(0, len(todo), CHUNK):
            job.chunk(todo[at:at + CHUNK])
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to continue.")
    job.finish(wanted)


class Job:
    def __init__(self, cfg, pdf, sizes, folder, log, records, by_hand, name, whole, total):
        self.cfg, self.pdf, self.sizes, self.folder, self.log, self.records = cfg, pdf, sizes, folder, log, records
        self.by_hand, self.name, self.whole, self.total = by_hand, name, whole, total
        self.reader, self.done, self.start = None, 0, time.time()

    def save(self, page: int, text: str, record: dict, im: Image.Image | None = None):
        from .feedback import note_source
        txt = self.folder / f"page{page:04d}.txt"
        if im is not None:
            im.save(txt.with_suffix(".jpg"), quality=92)
            note_source(txt, txt.with_suffix(".jpg"), self.name)
        txt.write_text(text + "\n", encoding="utf-8")
        self.records[page] = record
        write_json(self.log, dict(sorted(self.records.items())))

    def chunk(self, pages: list[int]):
        """Find the headers, read the pages, and read again what looks wrong."""
        first, last = max(1, pages[0] - margins.NEAR), min(len(self.sizes), pages[-1] + margins.NEAR)
        near = {n for p in pages for n in range(p - margins.NEAR, p + margins.NEAR + 1)}
        small = {n: g for n, g in small_pages(self.pdf, first, last).items() if n in near}
        cuts = {n: (0.0, 1.0) for n in small} if self.whole else margins.bodies(small)
        jobs = []
        for n in pages:
            entry = self.by_hand.get(n)
            if entry and same_picture(entry, small[n], cuts[n]):
                self.save(n, entry["text"], {"status": "corrected", "correction": entry["updated"], "bad": ""})
                self.done += 1
                continue
            if not margins.ink(small[n]).any():
                self.save(n, "", {"status": "blank", "bad": ""})
                self.done += 1
                continue
            w, h = self.sizes[n]
            dpi = 72 * math.sqrt(PAGE_PX / (w * h))
            im = picture(self.pdf, n, dpi)
            top, bottom = round(cuts[n][0] * im.height), round(cuts[n][1] * im.height)
            jobs.append({"page": n, "image": im.crop((0, top, im.width, bottom)),
                         "record": {"status": "read", "model": self.name, "body": [round(v, 4) for v in cuts[n]],
                                    "inside": count_inside(self.pdf, n, dpi, (0, top, im.width, bottom)),
                                    **({"correction": entry["updated"]} if entry else {})}})  # of another picture
        if jobs:
            self.read(jobs)

    def read(self, jobs: list[dict]):
        """Read prepared pictures: {"page", "image", "record"}."""
        if self.reader is None:
            self.reader = Reader(self.cfg, self.name)
            self.start = time.time()
            self.total -= self.done
            self.done = 0
        if statistics.median(j["record"]["inside"] for j in jobs) > 100:  # pages of similar length together
            jobs.sort(key=lambda j: -j["record"]["inside"])
        for at, answers in self.reader.batches([j["image"] for j in jobs]):
            for job, a in zip(jobs[at:], answers):
                job["record"] |= {"read": letters(a["text"]), "bad": a["bad"]}
                self.save(job["page"], a["text"], job["record"], job["image"])
            self.done += len(answers)
            self.progress([j["page"] for j in jobs[at:at + len(answers)]])
        self.second_look(jobs)

    def progress(self, pages: list):
        """Called after each batch."""
        left = (time.time() - self.start) / self.done * (self.total - self.done) / 60
        print(f"  {self.done}/{self.total}  pages {', '.join(map(str, pages))}: about {left:.0f} min left, "
              f"{self.reader.pace.size} pages at once", flush=True)

    def keep_first(self, page: int):
        """Keep the first reading of a page that a better one replaces."""
        (self.folder / "first_read").mkdir(exist_ok=True)
        txt = self.folder / f"page{page:04d}.txt"
        shutil.copyfile(txt, self.folder / "first_read" / txt.name)

    def second_look(self, jobs: list[dict]):
        """Read pages that repeat, or whose length is odd, in two halves. Reading the whole page again gives the same.

        Repeating is mostly caused by bad paper, so those pages are cleaned first. Not all pages are: it could take
        away faded strokes as well.
        """
        usual = expected(self.records)
        odd = [j for j in jobs if j["record"]["bad"] or distance(j["record"], usual) > OFF]
        if not odd:
            return
        print(f"  reading again in two parts: pages {', '.join(str(j['page']) for j in odd)}", flush=True)
        parts = [(j, p) for j in odd for p in halves(without_show_through(j["image"]) if j["record"]["bad"] else j["image"])]
        answers = self.reader.read([p for _, p in parts])
        for j in odd:
            mine = [a for (owner, _), a in zip(parts, answers) if owner is j]
            if len(mine) < 2:
                continue
            text = "\n\n".join(a["text"] for a in mine if a["text"])
            new = {**j["record"], "read": letters(text), "bad": next((a["bad"] for a in mine if a["bad"]), ""), "halves": True}
            old = j["record"]
            better = not new["bad"] if old["bad"] else not new["bad"] and distance(new, usual) < distance(old, usual)
            if better:
                self.keep_first(j["page"])
                self.save(j["page"], text, new)

    def finish(self, wanted: list[int]):
        """Write all pages that exist into one file, and say which ones a person should look at."""
        pages = sorted(n for n in self.records if (self.folder / f"page{n:04d}.txt").exists())
        texts = {n: (self.folder / f"page{n:04d}.txt").read_text(encoding="utf-8").strip() for n in pages}
        gone = {}
        if not self.whole:
            bodies = {n: r["body"] for n, r in self.records.items() if "body" in r}
            texts, gone = without_running_lines(texts, [e["text"] for e in self.by_hand.values()],
                                                {n: (top > 0, bottom < 1) for n, (top, bottom) in bodies.items()})
        book = self.folder.with_name(self.folder.name + ".txt")
        book.write_text("\n\n".join(t for t in texts.values() if t) + "\n", encoding="utf-8")
        usual = expected(self.records)
        check = {}
        for n in wanted:
            r = self.records.get(n)
            if r and r["status"] == "read":
                if r["bad"]:
                    check[n] = "the text " + ("repeats itself" if r["bad"] == "repeats" else "is too long")
                elif distance(r, usual) > OFF:
                    check[n] = "text may be missing" if r["read"] < r["inside"] * usual else "text may be repeated"
        counts = Counter(self.records[n]["status"] for n in wanted if n in self.records)
        if self.done and self.reader:
            minutes = (time.time() - self.start) / 60
            print(f"\nRead {self.done} pages in {minutes:.1f} min, {60 * minutes / self.done:.0f} seconds a page")
        cut = sum(self.records[n].get("body", [0, 1]) != [0, 1] for n in wanted if n in self.records)
        print(f"{rel(book.resolve())}: {len(pages)} pages. Of the pages you asked for: {counts['read']} read, "
              f"{counts['corrected']} taken from your corrections, {counts['blank']} blank")
        print(f"Header or footer left out: {cut} pages by the picture, {len(gone)} by the text")
        if usual is None and counts["read"]:
            print("This PDF has no text to compare with, so skipped text could not be looked for")
        for n, why in check.items():
            print(f"⚠️  page {n}: {why}")
        if counts["read"]:
            print(f"Correct the pages: ./mon feedback --out {rel(self.folder.parent.resolve())}")
