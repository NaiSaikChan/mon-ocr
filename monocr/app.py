"""`./mon app`: the whole way from a PDF or pictures to a finished document, in the browser, on this computer.

The steps are: add files, choose pages, read, correct, export. library.py keeps the documents, reading.py reads them in
the background, export.py writes the files, and web/ is what the browser shows.
"""

from __future__ import annotations

import json
import mimetypes
import shutil
import sys
import tempfile
import threading
import webbrowser
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlsplit

from . import export, feedback
from .config import INPUT, rel
from .feedback import place, with_boxes
from .library import FOLDER, Library, Refused
from .reading import Engine

WEB = Path(__file__).with_name("web")
FONTS = {"/font/text": "Pyidaungsu-2.5_Regular.ttf", "/font/bold": "Padauk-Bold.ttf"}
PORT = 8770
LARGEST = 2 * 2**30  # bytes in one file


class Handler(feedback.Handler):  # with its rule that only this computer's own page may ask
    library: Library
    engine: Engine
    drawing = threading.Semaphore(3)  # small pictures drawn at once
    protocol_version = "HTTP/1.1"

    def doc(self, doc_id) -> dict:
        return self.library.get(str(doc_id))

    def do_GET(self):
        if not self.allowed():
            return
        url = urlsplit(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path in ("/", "/app.css", "/app.js", "/words.js"):
                f = WEB / (url.path[1:] or "app.html")
                self.reply(f.read_bytes(), f"{mimetypes.guess_type(f.name)[0]}; charset=utf-8")
            elif url.path in FONTS:
                self.reply((INPUT / "fonts" / FONTS[url.path]).read_bytes(), "font/ttf")
            elif url.path == "/state":
                self.reply(self.state())
            elif url.path == "/doc":
                self.engine.watched = q["doc"]
                self.reply({**self.library.view(self.doc(q["doc"])), "engine": self.engine.status()})
            elif url.path == "/page":
                self.reply(self.library.page_view(self.doc(q["doc"]), q["key"]))
            elif url.path == "/block":
                self.reply(self.engine.block_answer(q["name"]))
            elif url.path == "/image":
                doc = self.doc(q["doc"])
                self.library.page(doc, q["key"])  # only keys that exist become a path
                self.reply(self.library.picture(doc, q["key"]).read_bytes(), "image/jpeg")
            elif url.path == "/view":
                with self.drawing:
                    data = self.library.view_picture(self.doc(q["doc"]), q["key"])
                self.reply(data, "image/jpeg")
            elif url.path == "/cover":
                self.reply((self.library.path(self.doc(q["doc"])) / "cover.jpg").read_bytes(), "image/jpeg")
            elif url.path == "/thumb":
                with self.drawing:
                    f = self.library.thumb(self.doc(q["doc"]), q["file"], int(q["page"]), int(q.get("turn", 0)))
                self.reply(f.read_bytes(), "image/jpeg")
            else:
                self.reply({"error": "not found"}, status=404)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the browser went to another page
        except (Refused, ValueError, KeyError, FileNotFoundError) as e:
            self.reply({"error": str(e) if isinstance(e, Refused) else "not found"}, status=404)

    def do_POST(self):
        if not self.allowed():
            self.close_connection = True  # what was sent is still unread
            return
        url = urlsplit(self.path)
        length = int(self.headers.get("Content-Length", 0))
        try:
            if url.path == "/upload":
                return self.upload({k: v[0] for k, v in parse_qs(url.query).items()}, length)
            sent = json.loads(self.rfile.read(length))
            if url.path == "/export":
                return self.export(sent)
            action = getattr(self, "do" + url.path.replace("/", "_"), None) if url.path[1:].isidentifier() else None
            if action is None:
                return self.reply({"error": "not found"}, status=404)
            self.reply(action(self.doc(sent["doc"]), sent) or {})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Refused as e:
            self.reply({"error": str(e)}, status=400)
        except (ValueError, KeyError, TypeError) as e:
            self.reply({"error": f"{type(e).__name__}: {e}"}, status=400)
        except OSError as e:
            self.reply({"error": "disk", "detail": str(e)}, status=500)

    # ---------------------------------------------------------------- what the browser asks for

    def state(self) -> dict:
        docs = [self.library.summary(d) for d in list(self.library.docs.values()) if d["files"]]
        return {"docs": sorted(docs, key=lambda d: d["updated"], reverse=True), "engine": self.engine.status()}

    def upload(self, q: dict, length: int):
        """One file. Without a document it starts a new one. With `cover` it is the picture for the cover of the book."""
        name = Path(unquote(q.get("name", "")).replace("\\", "/")).name[:200] or "file"
        new = None
        with tempfile.TemporaryDirectory(dir=self.library.folder) as folder:
            path = Path(folder) / "sent"
            try:
                if length > LARGEST or length > shutil.disk_usage(folder).free - 2**29:
                    raise Refused("large")
                with path.open("wb") as fh:
                    while length > 0:
                        part = self.rfile.read(min(length, 2**20))
                        if not part:
                            raise Refused("stopped")
                        fh.write(part)
                        length -= len(part)
                doc = self.doc(q["doc"]) if q.get("doc") else (new := self.library.create())
                if q.get("cover"):
                    self.library.set_cover(doc, path)
                else:
                    self.library.add_file(doc, name, path)
                self.reply(self.library.view(doc))
            except Refused:
                self.close_connection = length > 0
                if new:
                    self.library.delete(new)
                raise

    def do_configure(self, doc, sent):
        self.library.configure(doc, sent)
        return self.library.view(doc)

    def do_remove_file(self, doc, sent):
        self.library.remove_file(doc, sent["file"])
        return self.library.view(doc)

    def do_start(self, doc, sent):
        self.engine.start_reading(doc)

    def do_pause(self, doc, sent):
        self.engine.pause(doc)

    def do_delete(self, doc, sent):
        self.library.delete(doc)

    def do_save(self, doc, sent):
        self.library.save(doc, sent["key"], sent["blocks"], bool(sent["done"]), bool(sent.get("cleared")))
        return self.library.page_view(doc, sent["key"])

    def do_read_block(self, doc, sent):
        return {"name": self.engine.ask_block(doc, sent["key"], place({"boxes": [sent["box"]]})["boxes"][0])}

    def do_again(self, doc, sent):
        self.library.again(doc, sent["key"], int(sent["turn"]), bool(sent["margins"]))
        self.engine.changed.set()

    def do_restore(self, doc, sent):
        self.library.restore(doc, sent["key"])
        return self.library.page_view(doc, sent["key"])

    def do_find(self, doc, sent):
        return {"found": self.library.find(doc, sent["what"])}

    def do_replace(self, doc, sent):
        return {"count": self.library.replace(doc, sent["what"], sent["by"])}

    def do_undo_replace(self, doc, sent):
        self.library.undo_replace(doc)

    def export(self, sent: dict):
        doc, kind = self.doc(sent["doc"]), sent["format"]
        if kind not in export.FORMATS:
            raise Refused("format")
        wanted = set(sent["keys"])
        with self.library.lock:
            pages = self.library.pages[doc["id"]]
            keys = self.library.keys(doc)
            files = {f["id"]: f for f in doc["files"]}
            mixed = len({f["kind"] for f in files.values()}) > 1

            def name(i, k):  # the same as on the screen
                file, number = files[k.split("-")[0]], int(k.split("-")[1])
                return str(number) if file["kind"] == "pdf" else Path(file["name"]).stem if mixed else str(i)

            chosen = [(name(i, k), [(b["label"] in export.HEADINGS, b["text"]) for b in with_boxes(pages[k])] if pages[k]["text"] else [])
                      for i, k in enumerate(keys, 1) if k in wanted and k in pages]
            about = self.library.set_about(doc, sent.get("book", {}))
        book = export.Book(about["title"], about["author"], chosen, bool(sent.get("new_pages", True)), about["language"], about["year"])
        if not book.full_pages():
            raise Refused("no-text")
        if kind != "txt":
            book.cover = self.library.cover(doc)
        data, missing = export.write(book, kind)
        self.send_response(200)
        self.send_header("Content-Type", export.FORMATS[kind][0])
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-File-Name", quote(export.file_name(str(sent["name"]), kind)))
        self.send_header("X-Missing", quote(missing[:20]))
        self.end_headers()
        self.wfile.write(data)


def serve(library: Library, engine: Engine, port: int) -> ThreadingHTTPServer:
    handler = type("AppHandler", (Handler,), {"library": library, "engine": engine})
    try:
        return ThreadingHTTPServer(("127.0.0.1", port), handler)
    except OSError:  # the port is taken: use any free one
        return ThreadingHTTPServer(("127.0.0.1", 0), handler)


def main(cfg: dict, port: int = PORT, open_browser: bool = True):
    FOLDER.mkdir(exist_ok=True)
    if not shutil.which("pdftoppm"):
        print("⚠️  PDF files need poppler. Install it with: brew install poppler\n   Pictures can be read without it.")
    library = Library()
    engine = Engine(library, cfg)
    engine.start()
    server = serve(library, engine, port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Mon OCR is open at {url}\nYour documents are kept in {rel(FOLDER)}/ on this computer.\n"
          "Keep this window open while you work. Press Ctrl-C here to stop.", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Everything is saved: ./mon app opens it again.")
    finally:
        server.server_close()
        sys.stdout.flush()
