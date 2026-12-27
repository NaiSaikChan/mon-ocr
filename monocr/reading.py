"""Reads the documents of `./mon app` in the background, one after another, with the code of `./mon pdf`.

What to do next is always decided from the state of the library, so pausing, reading a page again or choosing more
pages needs no queue. Only a block that the user draws is asked for directly, and goes before everything else. When nothing is left to read, the model finds the place of each paragraph in the pictures.
"""

from __future__ import annotations

import json
import math
import secrets
import shutil
import subprocess
import sys
import threading
import time
from collections import deque

import numpy as np
from PIL import Image

from . import blocks as layout
from . import read_pdf
from .config import rel, write_json
from .feedback import paragraphs
from .library import Library, photo, turned
from .render_page import PAGE_PX

CHUNK = 16  # pages prepared together: fewer than in `./mon pdf`, so that the first ones are ready sooner
LAYOUT_BATCH = 4
SECONDS = 25.0  # a page on an M4, until this computer has been measured


class Paused(Exception):
    pass


class Job(read_pdf.Job):
    """Pages of one PDF, or a list of pictures. `keys` gives the key of a page in the library."""

    def __init__(self, engine: "Engine", doc: dict, keys: dict, pdf=None, sizes=None, whole=False):
        records = {n: engine.library.pages[doc["id"]][k]["record"] for n, k in keys.items() if k in engine.library.pages[doc["id"]]}
        super().__init__(engine.cfg, pdf, sizes, None, None, {n: r for n, r in records.items() if r.get("read")}, {},
                         engine.name, whole, len(keys))
        self.engine, self.doc, self.keys, self.reader = engine, doc, keys, engine.reader

    def save(self, page, text, record, im=None):
        self.records[page] = record
        self.engine.library.store(self.doc, self.keys[page], text, record, im)
        self.engine.stored.add(self.keys[page])

    def progress(self, pages):
        self.engine.read_blocks()
        self.engine.check(self.doc)

    def keep_first(self, page):
        pass


class Engine(threading.Thread):
    def __init__(self, library: Library, cfg: dict, make_reader=None):
        super().__init__(daemon=True)
        self.library, self.cfg, self.make_reader = library, cfg, make_reader or read_pdf.Reader
        self.reader, self.name = None, ""
        self.changed = threading.Event()
        self.phase, self.doc_id, self.watched = "", "", ""
        self.begin, self.stored, self.no_blocks = 0.0, set(), set()
        self.drawn: deque[dict] = deque()  # blocks to read
        self.answers: dict[str, dict] = {}  # what became of them, until the browser asks
        self.speed_file = library.folder / "speed.json"
        self.seconds = json.loads(self.speed_file.read_text())["seconds"] if self.speed_file.exists() else SECONDS

    # ---------------------------------------------------------------- called by the browser page

    def start_reading(self, doc: dict):
        with self.library.lock:
            for k in self.library.keys(doc):  # try again what failed
                if self.library.pages[doc["id"]].get(k, {}).get("status") == "failed":
                    del self.library.pages[doc["id"]][k]
            doc["state"], doc["error"] = "queued", ""
            self.library.write(doc)
        self.changed.set()

    def pause(self, doc: dict):
        with self.library.lock:
            if doc["state"] == "queued":
                doc["state"] = "paused"
                self.library.not_again(doc)
                self.library.write(doc)

    def ask_block(self, doc: dict, k: str, box: list[int]) -> str:
        """Read this part of a page as soon as possible. Returns a name to ask for the answer with."""
        self.library.draw(doc, k)
        name = secrets.token_hex(6)
        self.answers[name] = {"state": "waiting"}
        self.drawn.append({"name": name, "doc": doc, "key": k, "box": box})
        self.changed.set()
        return name

    def block_answer(self, name: str) -> dict:
        a = self.answers.get(name, {"state": "failed", "error": "block"})
        if a["state"] in ("read", "failed"):
            self.answers.pop(name, None)
        elif self.phase == "loading":
            return {"state": "loading"}
        return a

    def status(self) -> dict:
        doc = self.library.docs.get(self.doc_id)
        busy = self.phase in ("loading", "reading") and doc is not None
        left = len(self.library.todo(doc)) if busy else 0
        done = len(self.stored)
        rate = (time.time() - self.begin) / done if self.phase == "reading" and done >= 4 else self.seconds
        waited = time.time() - self.begin if self.phase == "reading" and not done else 0
        return {"phase": self.phase, "doc": self.doc_id if self.phase else "", "seconds": round(self.seconds, 1),
                "left": max(5, round(rate * left - waited)) if left else 0}

    # ---------------------------------------------------------------- the work

    def run(self):
        while True:
            self.changed.clear()
            if not self.step():
                self.changed.wait()

    def step(self) -> bool:
        """Do the next piece of work. False when there is none."""
        if self.drawn:
            self.doc_id = self.drawn[0]["doc"]["id"]
            try:
                self.load()
                self.phase = "drawn"
                self.read_blocks()
            except (Exception, SystemExit) as e:
                print(f"❌ The model could not be opened: {e!r}", file=sys.stderr, flush=True)
                while self.drawn:
                    self.answers[self.drawn.popleft()["name"]] = {"state": "failed", "error": "model"}
            finally:
                self.phase = self.doc_id = ""
            return True
        with self.library.lock:
            queued = [d for d in self.library.docs.values() if d["state"] == "queued"]
            doc = min(queued, key=lambda d: d["updated"], default=None)
        if doc:
            self.read(doc)
            return True
        if self.reader and (batch := self.without_blocks()):
            self.find_blocks(*batch)
            return True
        return False

    def check(self, doc: dict):
        if self.library.docs.get(doc["id"]) is not doc or doc["state"] != "queued":
            raise Paused

    def load(self):
        if self.reader is None:
            self.phase = "loading"
            from .evaluate import newest_stage
            stage = newest_stage()
            self.name = stage if stage in ("page", "final") else "published"
            self.reader = self.make_reader(self.cfg, self.name)

    def read_blocks(self):
        """The blocks that the user drew. Also called between two groups of pages, so that nobody waits for a whole book."""
        while self.drawn:
            b = self.drawn.popleft()
            self.answers[b["name"]] = {"state": "reading"}
            try:
                im, text = self.library.block_image(b["doc"], b["key"], b["box"]), ""
                if np.ptp(np.percentile(np.asarray(im.convert("L")), (0.1, 99.9))) > 40:  # else it is empty paper
                    a = self.reader.read([im])[0]
                    if a["bad"]:  # as for whole pages: mostly bad paper
                        a = self.reader.read([read_pdf.without_show_through(im)])[0]
                    text = a["text"]
                self.answers[b["name"]] = {"state": "read", "texts": paragraphs(text), "bad": bool(text and a["bad"])}
            except (Exception, SystemExit) as e:
                from .model import is_oom
                print(f"⚠️  {b['doc']['title']}, a block of {b['key']}: {e!r}", file=sys.stderr, flush=True)
                self.answers[b["name"]] = {"state": "failed", "error": "memory" if is_oom(e) else "block"}

    def read(self, doc: dict):
        self.doc_id, awake = doc["id"], None
        if shutil.which("caffeinate"):  # keep the Mac awake
            awake = subprocess.Popen(["caffeinate", "-ims"])
        try:
            self.load()
            self.phase, self.begin, self.stored = "reading", time.time(), set()
            while todo := self.library.todo(doc):  # a page can be asked for again meanwhile
                self.pages(doc, todo)
            self.finish(doc, "done")
        except Paused:
            pass
        except (Exception, SystemExit) as e:
            from .model import is_oom
            print(f"❌ {doc['title']}: {e!r}", file=sys.stderr, flush=True)
            self.finish(doc, "failed", "memory" if is_oom(e) else "model" if self.reader is None else str(e)[-300:])
        finally:
            if awake:
                awake.terminate()
            if len(self.stored) >= 4:
                self.seconds = (time.time() - self.begin) / len(self.stored)
                write_json(self.speed_file, {"seconds": self.seconds})
            self.phase = self.doc_id = ""

    def finish(self, doc: dict, state: str, error: str = ""):
        with self.library.lock:
            if self.library.docs.get(doc["id"]) is doc and doc["state"] == "queued":
                if state == "done" and self.library.todo(doc):
                    return  # asked for again just now
                doc["state"], doc["error"] = state, error
                self.library.write(doc)
                if state == "done":
                    self.compare(doc)

    def compare(self, doc: dict):
        """Point out pages whose length differs from what the text inside the PDF leads to expect."""
        pages = self.library.pages[doc["id"]]
        for file in doc["files"]:
            mine = {k: pages[k] for k in self.library.keys(doc) if k in pages and k.split("-")[0] == file["id"]}
            usual = read_pdf.expected({k: p["record"] for k, p in mine.items() if p["status"] == "read"})
            for k, p in mine.items():
                if p["status"] == "read" and not p["bad"] and read_pdf.distance(p["record"], usual) > read_pdf.OFF:
                    p["bad"] = "missing" if p["record"]["read"] < p["record"]["inside"] * usual else "repeats"
                    self.library.write_page(doc, k)

    def pages(self, doc: dict, todo: list[str]):
        """Pictures and turned pages are read as they are; the other pages of a PDF without their headers."""
        pictures, books = [], {}
        for k in todo:
            file_id, number = k.split("-")
            file = self.library.file(doc, file_id)
            again = self.library.pages[doc["id"]].get(k, {}).get("again") or {}
            if file["kind"] == "image" or str(int(number)) in file["turns"]:
                pictures.append((file, int(number), k))
            else:
                books.setdefault((file_id, not again.get("margins", doc["margins"])), []).append((int(number), k))
        for (file_id, whole), pages in books.items():
            pdf = self.library.path(doc) / self.library.file(doc, file_id)["path"]
            job = Job(self, doc, dict(pages), pdf, read_pdf.page_sizes(pdf), whole)
            for at in range(0, len(pages), CHUNK):
                self.careful(doc, [n for n, _ in pages[at:at + CHUNK]], job.keys, job.chunk)
        job = Job(self, doc, {k: k for *_, k in pictures})
        for at in range(0, len(pictures), CHUNK):
            files = {k: (file, n) for file, n, k in pictures[at:at + CHUNK]}
            self.careful(doc, list(files), job.keys, lambda keys: job.read([self.prepare(doc, *files[k], k) for k in keys]))

    def careful(self, doc: dict, pages: list, keys: dict, work):
        """When a group of pages fails, find the page that is the reason and go on with the others."""
        from .model import is_oom
        self.read_blocks()
        self.check(doc)
        try:
            work(pages)
        except Paused:
            raise
        except (Exception, SystemExit) as e:
            if isinstance(e, Exception) and is_oom(e):
                raise
            left = [p for p in pages if keys[p] not in self.stored]
            if len(pages) == 1:
                print(f"⚠️  {doc['title']}, page {pages[0]}: {e!r}", file=sys.stderr, flush=True)
                if left:
                    self.library.failed(doc, keys[pages[0]], str(e)[-300:])
            else:
                for p in left:
                    self.careful(doc, [p], keys, work)

    def prepare(self, doc: dict, file: dict, number: int, k: str) -> dict:
        source, turn = self.library.path(doc) / file["path"], file["turns"].get(str(number), 0)
        if file["kind"] == "pdf":
            w, h = read_pdf.page_sizes(source)[number]
            im = read_pdf.picture(source, number, 72 * math.sqrt(PAGE_PX / (w * h)))
        else:
            im = resized(photo(source))
        return {"page": k, "image": turned(im, turn), "record": {"status": "read", "model": self.name, "inside": 0, "turn": turn}}

    # ---------------------------------------------------------------- where the paragraphs are

    def without_blocks(self):
        with self.library.lock:
            docs = sorted(self.library.docs.values(), key=lambda d: (d["id"] == self.watched, d["updated"]), reverse=True)
            for doc in docs:
                found = [p["sha256"] for k in self.library.keys(doc) if (p := self.library.pages[doc["id"]].get(k))
                         and p["status"] == "read" and p["sha256"] not in self.no_blocks and layout.known(p["sha256"]) is None]
                if found:
                    paths = {p["sha256"]: self.library.picture(doc, k) for k, p in self.library.pages[doc["id"]].items()}
                    return doc, {sha: paths[sha] for sha in found[:LAYOUT_BATCH]}
        return None

    def find_blocks(self, doc: dict, pictures: dict):
        self.phase, self.doc_id = "blocks", doc["id"]
        self.no_blocks |= set(pictures)  # not twice when it fails
        try:
            images = []
            for path in pictures.values():
                with Image.open(path) as im:
                    images.append(im.convert("RGB"))
            for (sha, path), raw in zip(pictures.items(), self.reader.layout(images)):
                write_json(layout.FOLDER / f"{sha}.json", {"image": rel(path), "model": self.name, "blocks": layout.parse(raw)})
        except Exception as e:
            print(f"⚠️  The paragraphs of {doc['title']} were not found in the pictures: {e!r}", file=sys.stderr, flush=True)
        finally:
            self.phase = self.doc_id = ""


def resized(im: Image.Image) -> Image.Image:
    """The size at which pages are read."""
    from .render_page import MAX_UP
    k = min(MAX_UP, math.sqrt(PAGE_PX / (im.width * im.height)))
    return im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.Resampling.LANCZOS)
