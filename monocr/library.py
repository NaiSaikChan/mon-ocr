"""The documents of `./mon app`: which files they are made of, which pages to read, and the text of each page.

    library/ID/document.json       title, files, chosen pages, state
    library/ID/cover.jpg           the user's own picture for the cover of the exported book
    library/ID/f1.pdf              a copy of each file that was added
    library/ID/pages/f1-0003.json  text of page 3 of f1: as it was read, and with the corrections
    library/ID/pages/f1-0003.jpg   the picture that was read

A page is known by its file and number, so more pages of a book can be chosen later without losing the ones that are
done. Nothing here is used for training: that is what `./mon feedback` is for.
"""

from __future__ import annotations

import io
import json
import math
import re
import secrets
import shutil
import subprocess
import threading
import unicodedata
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

from . import blocks as layout
from . import read_pdf
from .config import ROOT, write_json
from .export import LANGUAGES
from .feedback import paragraphs, place, with_boxes, without_text
from .render_page import MAX_UP, PAGE_PX
from .text import ordered, plain, replace_styled

FOLDER = ROOT / "library"
TURNS = (0, 90, 180, 270)
THUMB = 280  # pixels
SHARP = 2400  # width in pixels of the page on the screen: sharp on a Retina display, and when it is enlarged


COVER = (1600, 2560)  # pixels, the most that shops and readers ask for
COVERS = ("first", "own", "none")  # the first page of the book, the user's own picture, no cover


class Refused(ValueError):
    """Something the user can correct. The text is a code that app.js explains in the user's language."""


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def typed(text: str) -> str:
    """What the user types, with the marks of each syllable in one order."""
    return ordered(unicodedata.normalize("NFC", text))


def plain_digits(text: str) -> str:
    """Burmese digits become 0-9."""
    return "".join(str(unicodedata.digit(c)) if c.isdigit() else c for c in text)


def chosen(text: str, last: int) -> list[int]:
    """Page numbers of "1-3,5"; digits may be Burmese."""
    text = plain_digits(text).replace("–", "-").replace("၊", ",")
    try:
        return read_pdf.chosen(text.strip(" ,"), last)
    except SystemExit:
        raise Refused("pages") from None


def key(file: dict, page: int) -> str:
    return f"{file['id']}-{page:04d}"


class Library:
    def __init__(self, folder: Path = FOLDER):
        self.folder = folder
        self.lock = threading.RLock()
        self.docs: dict[str, dict] = {}
        self.pages: dict[str, dict[str, dict]] = {}
        self.sharp: dict[tuple, bytes] = {}  # the last pages that were shown
        self.replaced: dict[str, dict[str, str]] = {}  # texts before the last "replace all", to undo it
        for f in sorted(folder.glob("*/document.json")):
            try:
                doc = json.loads(f.read_text(encoding="utf-8"))
                pages = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (f.parent / "pages").glob("*.json")}
                for page in pages.values():  # pages that were read before this rule was known
                    page |= {name: ordered(page[name]) for name in ("read", "text") if page.get(name)}
            except ValueError as e:
                print(f"⚠️  {f}: cannot be read ({e})")
                continue
            self.docs[doc["id"]], self.pages[doc["id"]] = doc, pages
            if doc["state"] == "queued":  # the program was stopped while it was reading
                doc["state"] = "paused"
                self.not_again(doc)

    # ---------------------------------------------------------------- documents and files

    def path(self, doc: dict) -> Path:
        return self.folder / doc["id"]

    def get(self, doc_id: str) -> dict:
        if doc_id not in self.docs:
            raise Refused("no-document")
        return self.docs[doc_id]

    def write(self, doc: dict):
        doc["updated"] = now()
        write_json(self.path(doc) / "document.json", doc)

    def create(self) -> dict:
        with self.lock:
            doc = {"id": datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2), "title": "", "author": "",
                   "created": now(), "updated": now(), "state": "new", "error": "", "margins": True, "files": []}
            (self.path(doc) / "pages").mkdir(parents=True)
            self.docs[doc["id"]], self.pages[doc["id"]] = doc, {}
            return doc

    def add_file(self, doc: dict, name: str, sent: Path) -> dict:
        """Take over a file that was sent. Its content decides what it is, not its name."""
        with sent.open("rb") as fh:
            head = fh.read(1024)
        if b"%PDF-" in head:
            kind, ext, count = "pdf", ".pdf", pdf_pages(sent)
        else:
            kind, ext, count = "image", picture_type(sent, head), 1
        with self.lock:
            number = 1 + max((int(f["id"][1:]) for f in doc["files"]), default=0)
            while (path := self.path(doc) / f"f{number}{ext}").exists():
                number += 1
            shutil.move(sent, path)
            file = {"id": f"f{number}", "name": name, "kind": kind, "path": path.name, "pages": count, "chosen": "", "turns": {}}
            doc["files"].append(file)
            doc["title"] = doc["title"] or re.sub(r"\.(pdf|png|jpe?g)$", "", name, flags=re.I)
            self.write(doc)
            return file

    def remove_file(self, doc: dict, file_id: str):
        with self.lock:
            file = self.file(doc, file_id)
            if doc["state"] == "queued":
                raise Refused("busy")
            doc["files"].remove(file)
            for k in [k for k in self.pages[doc["id"]] if k.split("-")[0] == file_id]:
                del self.pages[doc["id"]][k]
                for f in (self.path(doc) / "pages").glob(f"{k}.*"):
                    f.unlink()
            (self.path(doc) / file["path"]).unlink(missing_ok=True)
            self.write(doc)

    def delete(self, doc: dict):
        with self.lock:
            del self.docs[doc["id"]], self.pages[doc["id"]]
            shutil.rmtree(self.path(doc))

    def file(self, doc: dict, file_id: str) -> dict:
        for f in doc["files"]:
            if f["id"] == file_id:
                return f
        raise Refused("no-document")

    def configure(self, doc: dict, sent: dict):
        """Title, chosen pages, turned pages, order of the files."""
        with self.lock:
            files = doc["files"]
            if "files" in sent:
                asked = {f["id"]: f for f in sent["files"]}
                if set(asked) != {f["id"] for f in files}:
                    raise Refused("changed")
                new = []
                for file_id, a in asked.items():
                    old = self.file(doc, file_id)
                    chosen(str(a["chosen"]), old["pages"])
                    turns = {str(int(p)): int(t) for p, t in a["turns"].items() if int(t) in TURNS[1:]}
                    new.append({**old, "chosen": str(a["chosen"]), "turns": turns})
                files = new
            if doc["state"] == "queued" and files != doc["files"]:
                raise Refused("busy")
            doc |= {"files": files, "margins": bool(sent.get("margins", doc["margins"])),
                    "title": str(sent.get("title", doc["title"])).strip()[:200] or doc["title"],
                    "author": str(sent.get("author", doc["author"])).strip()[:200]}
            self.write(doc)

    # ---------------------------------------------------------------- the exported book

    def about(self, doc: dict) -> dict:
        """What the export box shows. `own` changes with the user's picture, and is empty without one."""
        own = self.path(doc) / "cover.jpg"
        book = {"title": "", "language": LANGUAGES[0], "year": "", "cover": COVERS[0], **doc.get("book", {})}
        return {**book, "title": book["title"] or doc["title"], "author": doc["author"],
                "own": str(own.stat().st_mtime_ns) if own.exists() else ""}

    def set_about(self, doc: dict, sent: dict) -> dict:
        """Title, author, language, year and kind of cover. What is not sent stays as it is."""
        with self.lock:
            old = self.about(doc)
            title, author, year = (str(sent.get(k, old[k])).strip()[:200] for k in ("title", "author", "year"))
            language, cover = sent.get("language", old["language"]), sent.get("cover", old["cover"])
            year = plain_digits(year)
            if not re.fullmatch(r"\d{0,4}", year):
                raise Refused("year")
            if language not in LANGUAGES or cover not in COVERS or cover == "own" and not old["own"]:
                raise ValueError("unknown language or cover")
            # The title follows the name of the document until the user gives the book another one.
            doc["book"] = {"title": "" if title == doc["title"] else title, "language": language, "year": year, "cover": cover}
            doc["author"] = author
            self.write(doc)
            return self.about(doc)

    def set_cover(self, doc: dict, sent: Path):
        """Take over the user's own picture for the cover."""
        with sent.open("rb") as fh:
            picture_type(sent, fh.read(1024))
        data = cover_file(photo(sent))
        with self.lock:
            (self.path(doc) / "cover.jpg").write_bytes(data)
            self.set_about(doc, {"cover": "own"})

    def cover(self, doc: dict) -> bytes:
        """The picture for the cover, or nothing. The first page is taken whole, also when it was not chosen to be read."""
        which = self.about(doc)["cover"]
        if which == "none":
            return b""
        if which == "own":
            return (self.path(doc) / "cover.jpg").read_bytes()
        file = doc["files"][0]
        source = self.path(doc) / file["path"]
        im = small_picture(source, 1, COVER[0], "-scale-to-x") if file["kind"] == "pdf" else photo(source)
        return cover_file(turned(im, file["turns"].get("1", 0)))

    # ---------------------------------------------------------------- pages

    def keys(self, doc: dict) -> list[str]:
        """The chosen pages, in order."""
        return [key(f, n) for f in doc["files"] for n in chosen(f["chosen"], f["pages"])]

    def todo(self, doc: dict) -> list[str]:
        pages = self.pages[doc["id"]]
        return [k for k in self.keys(doc) if k not in pages or pages[k].get("again")]

    def page(self, doc: dict, k: str) -> dict:
        if k not in self.pages[doc["id"]]:
            raise Refused("no-page")
        return self.pages[doc["id"]][k]

    def picture(self, doc: dict, k: str) -> Path:
        return self.path(doc) / "pages" / f"{k}.jpg"

    def write_page(self, doc: dict, k: str):
        write_json(self.path(doc) / "pages" / f"{k}.json", self.pages[doc["id"]][k])

    def store(self, doc: dict, k: str, text: str, record: dict, im: Image.Image | None):
        """Keep what the model read. A page that is read again loses its corrections, as the user was told."""
        with self.lock:
            if self.docs.get(doc["id"]) is not doc:
                return  # deleted meanwhile
            old = self.pages[doc["id"]].get(k, {})
            if old.get("status") == "drawn" and not old.get("again"):
                return  # the user began to draw blocks on it meanwhile
            sha = old.get("sha256", "")
            if im is not None:
                im.save(self.picture(doc, k), quality=90)
                sha = layout.image_id(self.picture(doc, k))
            self.pages[doc["id"]][k] = {"status": record["status"], "bad": record["bad"], "record": record, "sha256": sha,
                                        "read": text, "text": text, "places": None, "done": False}
            self.write_page(doc, k)

    def failed(self, doc: dict, k: str, why: str):
        """A page that could not be read. When it was read before, the older text stays."""
        with self.lock:
            if self.docs.get(doc["id"]) is not doc:
                return
            old = self.pages[doc["id"]].get(k)
            if old:
                old.pop("again", None)
            else:
                self.pages[doc["id"]][k] = {"status": "failed", "bad": "", "why": why, "record": {}, "sha256": "",
                                            "read": "", "text": "", "places": None, "done": False}
            self.write_page(doc, k)

    def draw(self, doc: dict, k: str):
        """The user draws a block on this page. A page without text is from now on read by its drawn blocks only."""
        with self.lock:
            if k not in self.keys(doc):
                raise Refused("no-page")
            page = self.pages[doc["id"]].get(k)
            if page and page.get("again"):
                raise Refused("reading")
            if page and page["status"] in ("read", "drawn"):
                return
            file_id, number = k.split("-")
            turn = self.file(doc, file_id)["turns"].get(str(int(number)), 0)
            kept = page or {"sha256": "", "read": "", "text": "", "places": None, "done": False}
            self.pages[doc["id"]][k] = {**kept, "status": "drawn", "bad": "", "record": {"status": "drawn", "turn": turn}}
            self.write_page(doc, k)

    def save(self, doc: dict, k: str, blocks: list[dict], done: bool, cleared: bool = False):
        """The user's text. It is kept as typed, except for the order of the marks: the spelling rules were applied when the page was read.
        `cleared`: the user removed all blocks, so those that the model finds are not offered any more."""
        with self.lock:
            page = self.page(doc, k)
            if page.get("again"):
                raise Refused("reading")
            parts = [(t, place(b)) for b in blocks for t in paragraphs(typed(str(b["text"])))]
            page |= {"text": "\n\n".join(t for t, _ in parts), "places": [p for _, p in parts], "done": done, "cleared": cleared}
            self.write_page(doc, k)
            doc["updated"] = now()

    def again(self, doc: dict, k: str, turn: int, margins: bool):
        with self.lock:
            file_id, number = k.split("-")
            file = self.file(doc, file_id)
            page = self.page(doc, k)
            file["turns"].pop(str(int(number)), None)
            if turn in TURNS[1:]:
                file["turns"][str(int(number))] = turn
            page["again"] = {"margins": margins}
            doc["state"], doc["error"] = "queued", ""
            self.write_page(doc, k)
            self.write(doc)

    def not_again(self, doc: dict):
        """Pages that were to be read again keep the text they have."""
        for k, page in self.pages[doc["id"]].items():
            if page.pop("again", None):
                self.write_page(doc, k)

    def restore(self, doc: dict, k: str):
        """Back to what was read."""
        with self.lock:
            page = self.page(doc, k)
            page |= {"text": page["read"], "places": None, "done": False, "cleared": False}
            self.write_page(doc, k)

    # ---------------------------------------------------------------- find and replace

    def find(self, doc: dict, what: str) -> list[dict]:
        """[{"key", "count", "around"}] of the pages that have this text."""
        what, out = typed(what), []
        for k in self.keys(doc) if what else []:
            text = plain(self.pages[doc["id"]].get(k, {}).get("text", ""))
            if n := text.count(what):
                i = text.index(what)
                a, b = max(0, i - 30), i + len(what)
                out.append({"key": k, "count": n, "around": [text[a:i], what, text[b:b + 30]]})
        return out

    def replace(self, doc: dict, what: str, by: str) -> int:
        what, by = typed(what), typed(by)
        if "\n" in what + by:
            raise Refused("one-line")
        with self.lock:
            before, count = {}, 0
            for hit in self.find(doc, what):
                page = self.page(doc, hit["key"])
                if page.get("again"):
                    continue
                before[hit["key"]] = page["text"], page["places"]
                # by paragraph, so that each one keeps its place in the picture
                parts = [(replace_styled(p["text"], what, by), p) for p in with_boxes(page)]
                parts = [(t, p) for t, p in parts if t.strip()]
                page["text"] = "\n\n".join(t for t, _ in parts)
                page["places"] = [{"label": p["label"], "boxes": p["boxes"]} for _, p in parts]
                count += hit["count"]
                self.write_page(doc, hit["key"])
            self.replaced[doc["id"]] = before
            return count

    def undo_replace(self, doc: dict):
        with self.lock:
            for k, (text, places) in self.replaced.pop(doc["id"], {}).items():
                if k in self.pages[doc["id"]]:
                    self.pages[doc["id"]][k] |= {"text": text, "places": places}
                    self.write_page(doc, k)

    # ---------------------------------------------------------------- what the browser shows

    def summary(self, doc: dict) -> dict:
        with self.lock:
            keys, pages = self.keys(doc), self.pages[doc["id"]]
            have = [pages[k] for k in keys if k in pages and not pages[k].get("again")]
            return {**{k: doc[k] for k in ("id", "title", "author", "state", "error", "created", "updated", "margins")},
                    "pages": len(keys), "ready": len(have), "done": sum(p["done"] for p in have),
                    "kinds": sorted({f["kind"] for f in doc["files"]}), "first": keys[0] if keys else ""}

    def view(self, doc: dict) -> dict:
        with self.lock:
            names = {f["id"]: f for f in doc["files"]}
            out = []
            for k in self.keys(doc):
                p, (file_id, number) = self.pages[doc["id"]].get(k), k.split("-")
                file = names[file_id]
                out.append({"key": k, "page": int(number) if file["kind"] == "pdf" else 0, "file": file["name"],
                            "status": "waiting" if not p or p.get("again") else p["status"],
                            "bad": bool(p and p["bad"]), "done": bool(p and p["done"]), "again": bool(p and p.get("again")),
                            "version": p["sha256"][:8] if p else ""})
            return {**self.summary(doc), "files": doc["files"], "list": out, "book": self.about(doc)}

    def page_view(self, doc: dict, k: str) -> dict:
        with self.lock:
            page = self.page(doc, k)
            found = with_boxes(page) if page["text"] else []
            return {"key": k, "status": page["status"], "bad": page["bad"], "done": page["done"], "why": page.get("why", ""),
                    "again": bool(page.get("again")), "blocks": found, "version": page["sha256"][:8],
                    "picture": self.picture(doc, k).exists(),
                    "turn": self.file(doc, k.split("-")[0])["turns"].get(str(int(k.split("-")[1])), 0),
                    "edited": page["text"] != page["read"], "searched": layout.known(page["sha256"]) is not None,
                    "cleared": bool(page.get("cleared")),
                    "free": without_text(page, [b for p in found for b in p["boxes"]])
                            if page["status"] == "read" and not page.get("cleared") else []}

    def page_image(self, doc: dict, k: str) -> tuple[Image.Image, int]:
        """The page as it is shown, drawn from the original file, and how many pixels the page has with header and footer.
        Larger than what the model reads, but the same part of the page, so that the boxes fit."""
        file_id, number = k.split("-")
        file = self.file(doc, file_id)
        turn, (top, bottom) = self.shown(doc, k)
        source = self.path(doc) / file["path"]
        im = small_picture(source, int(number), SHARP, "-scale-to-x") if file["kind"] == "pdf" else photo(source)
        whole = im.width * im.height
        return turned(im.crop((0, round(top * im.height), im.width, round(bottom * im.height))), turn), whole

    def shown(self, doc: dict, k: str) -> tuple[int, tuple[float, float]]:
        """How the page is turned, and its part between header and footer."""
        file_id, number = k.split("-")
        record = self.pages[doc["id"]].get(k, {}).get("record", {})
        turn = record.get("turn", self.file(doc, file_id)["turns"].get(str(int(number)), 0))
        return turn, tuple(record.get("body", (0, 1)))

    def block_image(self, doc: dict, k: str, box: list[int]) -> Image.Image:
        """One block (in thousandths of the page), at the size at which whole pages are read."""
        im, whole = self.page_image(doc, k)
        im = im.crop([round(v * side / 1000) for v, side in zip(box, im.size * 2)])
        scale = min(MAX_UP, math.sqrt(PAGE_PX / whole))
        return im.resize((max(28, round(im.width * scale)), max(28, round(im.height * scale))), Image.Resampling.LANCZOS)

    def view_picture(self, doc: dict, k: str) -> bytes:
        """The page for the screen."""
        if k not in self.keys(doc):
            raise Refused("no-page")
        what = (doc["id"], k, *self.shown(doc, k))
        if what not in self.sharp:
            im, _ = self.page_image(doc, k)
            im.thumbnail((SHARP, SHARP * 3))
            out = io.BytesIO()
            im.save(out, "JPEG", quality=90)
            with self.lock:
                while len(self.sharp) >= 12:
                    del self.sharp[next(iter(self.sharp))]
                self.sharp[what] = out.getvalue()
        return self.sharp.get(what) or self.view_picture(doc, k)

    def thumb(self, doc: dict, file_id: str, number: int, turn: int) -> Path:
        """A small picture of a page of a file, before it is read."""
        file = self.file(doc, file_id)
        if not 1 <= number <= file["pages"] or turn not in TURNS:
            raise Refused("no-page")
        folder = self.path(doc) / "thumbs"
        folder.mkdir(exist_ok=True)
        out = folder / f"{key(file, number)}-{turn}.jpg"
        if not out.exists():
            source = self.path(doc) / file["path"]
            if file["kind"] == "pdf":
                im = small_picture(source, number)
            else:
                with Image.open(source) as opened:
                    opened.draft("RGB", (THUMB * 2, THUMB * 2))
                    im = ImageOps.exif_transpose(opened).convert("RGB")
            im.thumbnail((THUMB, THUMB))
            tmp = out.with_name(f"{out.stem}-{secrets.token_hex(3)}.tmp")
            turned(im, turn).save(tmp, "JPEG", quality=80)
            tmp.replace(out)
        return out


def turned(im: Image.Image, turn: int) -> Image.Image:
    """Turned clockwise."""
    return im.rotate(-turn, expand=True) if turn else im


def picture_type(path: Path, head: bytes) -> str:
    """The ending for a PNG or JPEG file. Other files and damaged ones are refused. `head`: how the file begins."""
    try:
        with Image.open(path) as im:
            ext = {"PNG": ".png", "JPEG": ".jpg", "MPO": ".jpg"}.get(im.format)
            im.load()
    except Exception:
        raise Refused("damaged" if head.startswith((b"\x89PNG", b"\xff\xd8")) else "type") from None
    if not ext:
        raise Refused("type")
    return ext


def cover_file(im: Image.Image) -> bytes:
    im.thumbnail(COVER, Image.Resampling.LANCZOS)
    out = io.BytesIO()
    im.save(out, "JPEG", quality=88)
    return out.getvalue()


def poppler(*command) -> subprocess.CompletedProcess:
    if not shutil.which(command[0]):
        raise Refused("poppler")
    return subprocess.run([str(c) for c in command], capture_output=True)


def pdf_pages(pdf: Path) -> int:
    done = poppler("pdfinfo", pdf)
    count = re.search(rb"^Pages:\s+(\d+)", done.stdout, re.M)
    if done.returncode or not count or not int(count[1]):
        raise Refused("password" if b"password" in done.stderr.lower() else "damaged")
    return int(count[1])


def photo(path: Path) -> Image.Image:
    """A picture the right way up. A transparent background is paper, not black."""
    with Image.open(path) as opened:
        im = ImageOps.exif_transpose(opened)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
        return im.convert("RGB")


def small_picture(pdf: Path, page: int, size: int = THUMB, how: str = "-scale-to") -> Image.Image:
    """`how`: "-scale-to" sets the longer side, "-scale-to-x" the width."""
    other = ["-scale-to-y", -1] if how == "-scale-to-x" else []
    done = poppler("pdftoppm", "-f", page, "-l", page, how, size, *other, "-jpeg", "-jpegopt", "quality=95", "-singlefile", pdf)
    if done.returncode or not done.stdout:
        raise Refused("damaged")
    return Image.open(io.BytesIO(done.stdout)).convert("RGB")
