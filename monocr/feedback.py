"""`./mon feedback`: compare what was read with the page, correct it, and keep the pair for training and testing.

Each corrected page is three files in input/feedback/ (never in Git):
  NAME.png    a copy of the page image
  NAME.txt    the corrected text, a blank line between paragraphs
  NAME.json   what the model had read, where each paragraph is, and whether a person has checked the whole page

Only checked pages are used. Most go to `./mon render final`; every fifth one is kept for `./mon eval feedback`.
"""

from __future__ import annotations

import html
import json
import re
import shutil
import sys
import threading
import webbrowser
from collections import Counter
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from rapidfuzz.distance import Levenshtein

from . import blocks as layout
from .config import INPUT, ROOT, rel, write_json
from .evaluate import bare
from .render_page import page_target, real_pages
from .text import clean_text, plain, syllables

FOLDER = INPUT / "feedback"
SOURCES = "sources.json"  # written by `./mon page` next to the text files: which image each one came from
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
PICTURES = ("Image", "Picture", "Figure")  # blocks without text
TEST_EVERY = 5  # one checked page in five is for testing only
PORT = 8765


# --------------------------------------------------------------------------- comparing

def pieces(text: str) -> list[str]:
    """Syllables, English words, spaces and line breaks: the units that a reader sees as right or wrong."""
    return [s for part in re.findall(r"\n+|[^\S\n]+|[A-Za-z0-9]+|[^\sA-Za-z0-9]+", text) for s in syllables(part) or [part]]


def changes(read: str, right: str) -> list[tuple[str, str, str]]:
    """(kind, what the model read, corrected text) from start to end; kind "equal" is the unchanged text between."""
    a, b = pieces(read), pieces(right)
    return [(op.tag, "".join(a[op.src_start:op.src_end]), "".join(b[op.dest_start:op.dest_end]))
            for op in Levenshtein.opcodes(a, b)]


def changes_html(read: str, right: str) -> str:
    """The corrected text with its changes marked. Burmese NGA + asat is underlined, because fonts draw it like Mon NGA.
    With a tone mark it is certain to be Burmese (text.burmese_nga), so there is nothing to check."""
    mark = lambda s: re.sub("(\u1004\u103a)(?!\u1038)", r"<u>\1</u>", html.escape(s))
    show = lambda s: mark(s).replace("\n", "↵\n")
    out = []
    for kind, old, new in changes(read, right):
        if kind == "equal":
            out.append(mark(new))
        else:
            out.append((f"<del>{show(old)}</del>" if old else "") + (f"<ins>{show(new)}</ins>" if new else ""))
    return "".join(out)


def shingles(text: str, n: int = 12) -> set[str]:
    t = bare(text)
    return {t[i:i + n] for i in range(len(t) - n + 1)}


def held_out() -> dict[str, set[str]]:
    """Text of everything that is for testing only."""
    texts = {f"input/pages/test/{img.name}": text for img, text in real_pages("test")}
    texts |= {rel(p): p.read_text(encoding="utf-8-sig") for p in sorted((INPUT / "real").rglob("*.txt"))}
    texts |= {rel(FOLDER / f"{e['id']}.txt"): e["text"] for e in entries() if e["use"] == "test"}
    return {name: s for name, t in texts.items() if len(s := shingles(t)) > 8}  # a few words can be anywhere


def overlap(text: str, tests: dict[str, set[str]]) -> str:
    """Name of the test material that this text also contains, or "". Works for other scans of the same page."""
    mine = shingles(text)
    return next((name for name, s in tests.items() if len(s & mine) >= len(s) / 2), "")


# --------------------------------------------------------------------------- storage

def entries() -> list[dict]:
    """Every page in input/feedback/, with its corrected text, both by the spelling rules of today."""
    out = []
    for f in sorted(FOLDER.glob("*.json")):
        e = json.loads(f.read_text(encoding="utf-8"))
        text = f.with_suffix(".txt").read_text(encoding="utf-8")
        out.append({**e, "read": clean_text(e["read"]), "text": clean_text(text)})
    return out


def find_image(txt: Path) -> tuple[Path | None, str]:
    """The page that a text file was read from, and the model that read it."""
    f = txt.parent / SOURCES
    source = json.loads(f.read_text(encoding="utf-8")).get(txt.stem) if f.exists() else None
    if source and (ROOT / source["image"]).exists():
        return ROOT / source["image"], source["model"]
    near = [folder / f"{txt.stem}{ext}" for folder in (txt.parent, INPUT / "pages") for ext in IMAGE_TYPES]
    return next((p for p in near if p.exists()), None), ""


def note_source(txt: Path, image: str | Path, model: str):
    f = txt.parent / SOURCES
    known = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    write_json(f, {**known, txt.stem: {"image": rel(Path(image).resolve()), "model": model}})


class Store:
    """The pages to show: what was read into `output/`, and what is already in input/feedback/."""

    def __init__(self, out_dir: Path):
        self.lock = threading.Lock()
        self.pages: dict[str, dict] = {}
        tests = {layout.image_id(p) for p, _ in real_pages("test")}
        saved = {e["sha256"]: e for e in entries()}
        self.no_image = self.for_testing = 0
        for e in saved.values():
            self.pages[e["id"]] = {**e, "image_path": FOLDER / e["image"]}
        for txt in sorted(out_dir.rglob("*.txt")):
            img, model = find_image(txt)
            if not img or img.suffix.lower() not in IMAGE_TYPES:
                self.no_image += 1
                continue
            sha = layout.image_id(img)
            if sha in tests:
                self.for_testing += 1
                continue
            if sha in saved:
                continue
            folder = "" if txt.parent == out_dir else f"{txt.parent.name}/"
            page_id = re.sub(r"[^\w.-]+", "-", f"{folder}{txt.stem}") + f"-{sha[:8]}"
            text = clean_text(txt.read_text(encoding="utf-8-sig"))
            self.pages.setdefault(page_id, {
                "id": page_id, "name": f"{folder}{txt.stem}", "image": page_id + img.suffix.lower(), "sha256": sha,
                "source": rel(img), "model": model, "read": text, "text": text, "status": "new", "use": None,
                "image_path": img})

    def save(self, page_id: str, sent: list[dict], checked: bool) -> str:
        """Keep a correction: blocks of {"text", "label", "boxes"} in reading order. Returns a message, or ""."""
        with self.lock:
            page = self.pages[page_id]
            parts = [(t, place(b)) for b in sent for t in paragraphs(clean_text(b["text"]) if checked else b["text"])]
            if not parts:
                raise ValueError("The page has no text, so it was not saved")
            text, places = "\n\n".join(t for t, _ in parts), [p for _, p in parts]
            message = ""
            if checked:
                if page["use"] is None:
                    given = sum(p["use"] is not None for p in self.pages.values())
                    page["use"] = "test" if given % TEST_EVERY == TEST_EVERY - 1 else "train"
                if page["use"] == "train" and (same := overlap(text, held_out())):
                    message = f"Saved, but not used for training: {same} has the same text and is for testing only"
            FOLDER.mkdir(parents=True, exist_ok=True)
            copy = FOLDER / page["image"]
            if not copy.exists():
                shutil.copyfile(page["image_path"], copy)
                page["image_path"] = copy
            page |= {"text": text, "places": places, "status": "checked" if checked else "draft",
                     "updated": datetime.now().astimezone().isoformat(timespec="seconds")}
            replace(FOLDER / f"{page_id}.txt", text + "\n")
            record = {k: v for k, v in page.items() if k not in ("text", "image_path")}
            replace(FOLDER / f"{page_id}.json", json.dumps(record, ensure_ascii=False, indent=2))
            if checked:  # typed by hand and not in Git: a later mistake must not lose it
                with (FOLDER / "history.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"id": page_id, "time": page["updated"], "text": text}, ensure_ascii=False) + "\n")
            return message


def paragraphs(text: str) -> list[str]:
    return [p.strip("\n") for p in re.split(r"\n\s*\n", text) if p.strip()]


def with_boxes(page: dict) -> list[dict]:
    """The paragraphs of a page, each with its label and its boxes in the picture (thousandths of the page)."""
    texts, places = paragraphs(page["text"]), page.get("places")
    if not places or len(places) != len(texts) or not (page.get("cleared") or any(p["boxes"] for p in places)):  # not placed yet
        found = [b for b in layout.known(page["sha256"]) or [] if b["label"] not in PICTURES]
        lengths = [len(plain(t)) for t in texts]
        matches = layout.match(lengths, layout.sizes(found, sum(lengths)))
        largest = lambda k: max((found[i] for i in k), key=lambda b: b["count"])
        places = [{"label": largest(k)["label"] if k else "Text", "boxes": [found[i]["box"] for i in k]}
                  for k in matches]
    return [{"text": t, **p} for t, p in zip(texts, places)]


def without_text(page: dict, used: list[list[int]]) -> list[dict]:
    """Blocks that the model saw in the picture, but that no paragraph belongs to."""
    def covered(a, b):
        w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
        return w > 0 and h > 0 and w * h >= (a[2] - a[0]) * (a[3] - a[1]) / 2
    return [{"label": b["label"], "box": b["box"]} for b in layout.known(page["sha256"]) or []
            if b["label"] not in PICTURES and not any(covered(b["box"], u) for u in used)]


def place(block: dict) -> dict:
    """Label and boxes that the browser sent, checked."""
    boxes = [[int(v) for v in b] for b in block.get("boxes", [])]
    if any(len(b) != 4 or not (0 <= b[0] < b[2] <= 1000 and 0 <= b[1] < b[3] <= 1000) for b in boxes):
        raise ValueError("A block has a wrong position, so the page was not saved")
    return {"label": str(block.get("label", "Text")), "boxes": boxes}


def replace(path: Path, text: str):
    """Write a file in one step, so that a stop in the middle leaves the old one."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# --------------------------------------------------------------------------- use

def pages(use: str) -> list[tuple[Path, str]]:
    """(image, label) of the checked pages for "train" or "test"."""
    chosen = [e for e in entries() if e["status"] == "checked" and e["use"] == use]
    tests = held_out() if use == "train" and chosen else {}
    out = []
    for e in chosen:
        if same := overlap(e["text"], tests):
            print(f"  feedback {e['name']}: left out, the same text is in {same}")
        else:
            # `./mon page` writes a line break inside a paragraph as one line break, so here it stays one.
            out.append((FOLDER / e["image"], page_target(e["text"], keep_lines=True)))
    return out


def summary(items) -> dict:
    """How many pages there are, and which mistakes come back most often."""
    items = [e for e in items if e["status"] != "new"]
    checked = [e for e in items if e["status"] == "checked"]
    wrong = Counter((old, new) for e in items for kind, old, new in changes(e["read"], e["text"]) if kind != "equal")
    return {"checked": len(checked), "drafts": len(items) - len(checked),
            "train": sum(e["use"] == "train" for e in checked), "test": sum(e["use"] == "test" for e in checked),
            "corrections": sum(wrong.values()), "frequent": [[a, b, n] for (a, b), n in wrong.most_common(30)]}


def report():
    s = summary(entries())
    print(f"{s['checked']} checked pages ({s['train']} for training, {s['test']} for testing), {s['drafts']} drafts, "
          f"{s['corrections']} corrections")
    show = lambda t: "∅" if not t else t.replace("\n", "↵").replace(" ", "␣")
    if s["frequent"]:
        print("Most frequent (read → corrected):")
    for old, new, n in s["frequent"][:20]:
        print(f"  {n:>4}  {show(old)} → {show(new)}")


# --------------------------------------------------------------------------- the page in the browser

class Handler(BaseHTTPRequestHandler):
    store: Store

    def log_message(self, *args):
        pass

    def reply(self, body, kind: str = "application/json", status: int = 200):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def allowed(self) -> bool:
        """Only this computer's own page: other websites open in the browser must not reach the texts."""
        port = self.server.server_address[1]
        ok = self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")
        if not ok or (self.command == "POST" and self.headers.get("X-Mon-Feedback") != "1"):
            self.reply({"error": "not allowed"}, status=403)
            return False
        return True

    def view(self, page: dict) -> dict:
        found = with_boxes(page)
        return {k: page[k] for k in ("id", "name", "status", "use")} | {
            "blocks": found, "free": without_text(page, [b for p in found for b in p["boxes"]]),
            "searched": layout.known(page["sha256"]) is not None,
            "read": paragraphs(page["read"]), "changes": changes_html(page["read"], page["text"])}

    def do_GET(self):
        if not self.allowed():
            return
        url = urlsplit(self.path)
        page = self.store.pages.get(parse_qs(url.query).get("id", [""])[0])
        if url.path == "/":
            self.reply(Path(__file__).with_name("feedback.html").read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/font":
            self.reply((INPUT / "fonts" / "Pyidaungsu-2.5_Regular.ttf").read_bytes(), "font/ttf")
        elif url.path == "/pages":
            items = list(self.store.pages.values())
            self.reply({"pages": [{k: p[k] for k in ("id", "name", "status", "use")}
                                  for p in sorted(items, key=lambda p: p["name"])], "summary": summary(items)})
        elif url.path == "/page" and page:
            self.reply(self.view(page))
        elif url.path == "/image" and page:
            self.reply(page["image_path"].read_bytes(), IMAGE_TYPES[page["image_path"].suffix.lower()])
        else:
            self.reply({"error": "not found"}, status=404)

    def do_POST(self):
        if not self.allowed():
            return
        try:
            sent = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            message = self.store.save(sent["id"], sent["blocks"], bool(sent["checked"]))
            self.reply({**self.view(self.store.pages[sent["id"]]), "message": message})
        except (ValueError, KeyError, TypeError) as e:
            self.reply({"error": str(e)}, status=400)
        except OSError as e:
            self.reply({"error": f"could not write the file: {e}"}, status=500)


def serve(store: Store, port: int) -> ThreadingHTTPServer:
    handler = type("PageHandler", (Handler,), {"store": store})
    try:
        return ThreadingHTTPServer(("127.0.0.1", port), handler)
    except OSError:  # the port is taken: use any free one
        return ThreadingHTTPServer(("127.0.0.1", 0), handler)


def main(out_dir: str, port: int = PORT, open_browser: bool = True):
    store = Store(Path(out_dir).resolve())
    if store.no_image:
        print(f"{store.no_image} text files left out: no .png or .jpg page image was found for them")
    if store.for_testing:
        print(f"{store.for_testing} text files left out: their pages are in input/pages/test/")
    if not store.pages:
        sys.exit(f"Nothing to check in {out_dir}/ yet. Read some pages first: ./mon page page1.png")
    if missing := sum(layout.known(p["sha256"]) is None for p in store.pages.values()):
        print(f"{missing} pages have no blocks in the picture yet. To find them, about 11 seconds a page: ./mon blocks")
    server = serve(store, port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"{len(store.pages)} pages to check at {url}\nCorrections are saved in {rel(FOLDER)}/. Press Ctrl-C here to stop.",
          flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
        report()
    finally:
        server.server_close()
