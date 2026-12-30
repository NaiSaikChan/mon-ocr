"""./mon app: documents, reading in the background with a stand-in for the model, and the exported files."""

import io
import json
import shutil
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import xml.dom.minidom
import zipfile
from pathlib import Path
from unittest import mock
from urllib.parse import quote, unquote

from PIL import Image, ImageDraw

from monocr import app, blocks, export, read_pdf, reading
from monocr.library import Library, Refused, chosen

TEXT = "ဂွံဗှ်ကေတ်လိက် (Mon) ဂှ်\nကြဴနူဂှ်\n\nဥဒါန် ၁၂၃။"


class FakeReader:
    """Answers with the same text for every page. The third picture it gets is one that breaks it, if asked."""
    broken = None

    def __init__(self, cfg, name):
        self.pace, self.seen = read_pdf.Pace(), []

    def batches(self, images):
        for at in range(0, len(images), 2):
            group = images[at:at + 2]
            if any(im.getpixel((5, 5)) == self.broken for im in group):
                raise ValueError("broken picture")
            self.seen += [im.size for im in group]
            yield at, [{"text": TEXT, "bad": ""} for _ in group]

    def read(self, images):
        return [a for _, answers in self.batches(images) for a in answers]

    def layout(self, images):
        return ['[{"label": "Section-Header", "bbox": "100 50 900 100", "count": 35},'
                ' {"label": "Text", "bbox": "100 120 900 400", "count": 12}]' for _ in images]


def picture(color="white", size=(300, 420), kind="PNG") -> bytes:
    im = Image.new("RGB", size, color)
    ImageDraw.Draw(im).rectangle((60, 60, 200, 80), fill="black")
    out = io.BytesIO()
    im.save(out, kind)
    return out.getvalue()


class AppTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for p in (mock.patch.object(blocks, "FOLDER", self.root / "blocks"), mock.patch("monocr.evaluate.newest_stage", lambda: "final"),
                  mock.patch.object(reading.shutil, "which", lambda n, which=shutil.which: None if n == "caffeinate" else which(n)),
                  mock.patch.dict("sys.modules", {"monocr.model": mock.Mock(is_oom=lambda e: "out of memory" in str(e))})):
            p.start()
            self.addCleanup(p.stop)
        self.library = Library(self.root)
        self.engine = reading.Engine(self.library, {}, FakeReader)

    def add(self, doc, name, data):
        sent = self.root / "sent"
        sent.write_bytes(data)
        return self.library.add_file(doc, name, sent)

    def document(self, *names):
        doc = self.library.create()
        for n in names:
            self.add(doc, n, picture())
        return doc

    def read(self, doc):
        self.engine.start_reading(doc)
        while self.engine.step():
            pass

    def test_read_correct_and_keep(self):
        doc = self.document("a.png", "b.png")
        self.read(doc)
        self.assertEqual((doc["state"], self.library.todo(doc)), ("done", []))
        page = self.library.page_view(doc, "f1-0001")
        self.assertEqual([(b["label"], b["boxes"]) for b in page["blocks"]],
                         [("Section-Header", [[100, 50, 900, 100]]), ("Text", [[100, 120, 900, 400]])])
        page["blocks"][1]["text"] = "ပြင်ပြီး"
        self.library.save(doc, "f1-0001", page["blocks"], True)
        again = Library(self.root)
        kept = again.page_view(again.docs[doc["id"]], "f1-0001")
        self.assertEqual((kept["blocks"][1]["text"], kept["done"], kept["edited"]), ("ပြင်ပြီး", True, True))
        self.assertEqual(kept["blocks"][1]["boxes"], [[100, 120, 900, 400]])
        self.library.restore(doc, "f1-0001")
        self.assertFalse(self.library.page_view(doc, "f1-0001")["edited"])

    def test_a_page_that_cannot_be_read_does_not_stop_the_others(self):
        doc = self.document("a.png", "b.png")
        self.add(doc, "c.png", picture("red"))
        self.add(doc, "d.png", picture())
        with mock.patch.object(FakeReader, "broken", (255, 0, 0)):
            self.read(doc)
        self.assertEqual([p["status"] for p in self.library.view(doc)["list"]], ["read", "read", "failed", "read"])
        self.read(doc)  # "continue" tries it again
        self.assertEqual(self.library.view(doc)["list"][2]["status"], "read")

    def test_memory_full_and_pause(self):
        doc = self.document("a.png", "b.png")
        with mock.patch.object(FakeReader, "batches", side_effect=RuntimeError("out of memory")):
            self.read(doc)
        self.assertEqual((doc["state"], doc["error"]), ("failed", "memory"))
        real = self.library.store
        self.engine.start_reading(doc)
        with mock.patch.object(self.library, "store", side_effect=lambda *a: (real(*a), self.engine.pause(doc))):
            self.engine.step()
        self.assertEqual(doc["state"], "paused")

    def test_reading_a_page_again(self):
        doc = self.document("a.png")
        self.read(doc)
        self.library.save(doc, "f1-0001", [{"text": "က", "label": "Text", "boxes": []}], True)
        self.library.again(doc, "f1-0001", 90, True)
        with self.assertRaises(Refused):  # not while it waits
            self.library.save(doc, "f1-0001", [{"text": "ခ"}], False)
        while self.engine.step():
            pass
        page = self.library.page_view(doc, "f1-0001")
        self.assertEqual((page["edited"], page["done"], page["turn"]), (False, False, 90))
        wide, high = self.engine.reader.seen[-1]
        self.assertGreater(wide, high)

    def test_a_drawn_block_is_read_alone(self):
        doc = self.document("a.png", "b.png", "c.png")
        steps = lambda: [None for _ in iter(self.engine.step, False)]
        asked = self.engine.ask_block(doc, "f1-0001", [100, 100, 700, 300])  # nothing was read before
        steps()
        self.assertEqual(self.engine.block_answer(asked), {"state": "read", "texts": TEXT.split("\n\n"), "bad": False})
        (wide, high), = self.engine.reader.seen  # only this part of this page, as large as in a whole page
        self.assertAlmostEqual(wide / high, 180 / 84, 1)
        self.assertGreater(wide, 400)
        self.assertEqual([p["status"] for p in self.library.view(doc)["list"]], ["drawn", "waiting", "waiting"])
        self.library.save(doc, "f1-0001", [{"text": "က", "boxes": [[100, 100, 700, 300]]}], False)
        self.read(doc)
        self.assertEqual(self.library.page(doc, "f1-0001")["text"], "က")  # the others are read, this one stays
        empty = self.engine.ask_block(doc, "f2-0001", [100, 600, 700, 900])
        steps()
        self.assertEqual(self.engine.block_answer(empty)["texts"], [])
        with mock.patch.object(FakeReader, "batches", side_effect=ValueError("broken")):
            asked = self.engine.ask_block(doc, "f2-0001", [100, 100, 700, 300])
            steps()
        self.assertEqual(self.engine.block_answer(asked), {"state": "failed", "error": "block"})
        self.library.again(doc, "f1-0001", 0, True)
        with self.assertRaises(Refused):
            self.engine.ask_block(doc, "f1-0001", [100, 100, 700, 300])
        steps()
        self.assertEqual(self.library.page(doc, "f1-0001")["status"], "read")

    def test_a_drawn_block_does_not_wait_for_the_book(self):
        doc = self.document("a.png", "b.png", "c.png", "d.png", "e.png", "f.png")
        real, asked, order = self.library.store, [], []
        def store(d, k, *more):
            real(d, k, *more)
            order.append(k)
            if k == "f1-0001":
                asked.append(self.engine.ask_block(doc, "f6-0001", [100, 100, 700, 300]))
        with mock.patch.object(self.library, "store", side_effect=store), \
                mock.patch.object(self.engine, "read_blocks", side_effect=lambda f=self.engine.read_blocks: (order.append("blocks") if self.engine.drawn else None, f())):
            self.read(doc)
        self.assertEqual(order[:3], ["f1-0001", "f2-0001", "blocks"])
        self.assertEqual(self.engine.block_answer(asked[0])["state"], "read")
        self.assertEqual(self.library.page(doc, "f6-0001")["status"], "drawn")  # not replaced by the whole page

    def test_removed_blocks_do_not_come_back(self):
        doc = self.document("a.png")
        self.read(doc)
        self.library.save(doc, "f1-0001", [{"text": "", "boxes": []}], False, True)
        page = self.library.page_view(doc, "f1-0001")
        self.assertEqual((page["blocks"], page["free"], page["cleared"]), ([], [], True))
        self.library.restore(doc, "f1-0001")
        self.assertEqual(len(self.library.page_view(doc, "f1-0001")["blocks"]), 2)

    def test_a_deleted_document_does_not_come_back(self):
        doc = self.document("a.png")
        self.engine.start_reading(doc)
        with mock.patch.object(FakeReader, "read", autospec=True), \
                mock.patch.object(FakeReader, "batches", autospec=True, side_effect=lambda s, i: (self.library.delete(doc), iter([(0, [{"text": "က", "bad": ""}])]))[1]):
            self.engine.step()
        self.assertFalse((self.root / doc["id"]).exists())

    def test_find_and_replace(self):
        doc = self.document("a.png", "b.png")
        self.read(doc)
        self.assertEqual([(h["key"], h["count"]) for h in self.library.find(doc, "ဂှ်")], [("f1-0001", 2), ("f2-0001", 2)])
        self.assertEqual(self.library.replace(doc, "ဂှ်", "ဂျ"), 4)
        page = self.library.page_view(doc, "f2-0001")
        self.assertNotIn("ဂှ်", page["blocks"][0]["text"])
        self.assertEqual(page["blocks"][1]["boxes"], [[100, 120, 900, 400]])
        self.library.undo_replace(doc)
        self.assertEqual(len(self.library.find(doc, "ဂှ်")), 2)

    def test_the_marks_of_a_syllable_have_one_order(self):
        wrong, right = "\u1005\u103e\u103a\u1031\u102c", "\u1005\u103e\u1031\u102c\u103a"
        doc = self.document("a.png")
        self.read(doc)
        file = next(self.root.glob("*/pages/f1-0001.json"))
        file.write_text(file.read_text(encoding="utf-8").replace("ဂှ်", wrong), encoding="utf-8")  # as an older version kept it
        library = Library(self.root)
        doc = library.docs[doc["id"]]
        self.assertIn(right, library.page_view(doc, "f1-0001")["blocks"][0]["text"])
        self.assertEqual([h["count"] for h in library.find(doc, wrong)], [2])
        page = library.page_view(doc, "f1-0001")
        page["blocks"][1]["text"] = wrong
        library.save(doc, "f1-0001", page["blocks"], False)
        self.assertEqual(library.page_view(doc, "f1-0001")["blocks"][1]["text"], right)

    def test_find_and_replace_in_bold_text(self):
        doc = self.document("a.png")
        self.read(doc)
        self.library.save(doc, "f1-0001", [{"text": "က <b>and, b</b>ut <i>or</i>", "label": "Text", "boxes": []}], False)
        self.assertEqual(self.library.find(doc, "b>"), [])
        self.assertEqual(self.library.find(doc, "but o")[0]["around"], ["က and, ", "but o", "r"])
        self.assertEqual(self.library.replace(doc, "but", "yet"), 1)
        self.assertEqual(self.library.page_view(doc, "f1-0001")["blocks"][0]["text"], "က <b>and, yet</b> <i>or</i>")

    def test_files_are_known_by_their_content(self):
        doc = self.library.create()
        for name, data, code in (("a.pdf", b"text", "type"), ("a.png", b"\x89PNG\r\n\x1a\nxx", "damaged"), ("a.gif", picture(kind="GIF"), "type")):
            with self.assertRaises(Refused) as e:
                self.add(doc, name, data)
            self.assertEqual(str(e.exception), code)
        self.assertEqual(self.add(doc, "photo", picture(kind="JPEG"))["path"], "f1.jpg")

    def test_page_numbers(self):
        self.assertEqual(chosen("၁-၃, 5", 9), [1, 2, 3, 5])
        for bad in ("0", "8-12", "3-1", "x"):
            with self.assertRaises(Refused):
                chosen(bad, 9)

    @unittest.skipUnless(shutil.which("pdftoppm"), "needs poppler")
    def test_more_pages_of_a_book_later(self):
        pages = [Image.open(io.BytesIO(picture())) for _ in range(5)]
        out = io.BytesIO()
        pages[0].save(out, "PDF", save_all=True, append_images=pages[1:])
        doc = self.library.create()
        file = self.add(doc, "book.pdf", out.getvalue())
        self.assertEqual((file["pages"], doc["title"]), (5, "book"))
        self.library.configure(doc, {"files": [{"id": "f1", "chosen": "2-3", "turns": {}}], "margins": False})
        self.read(doc)
        self.library.save(doc, "f1-0002", [{"text": "က", "boxes": []}], True)
        self.library.configure(doc, {"files": [{"id": "f1", "chosen": "", "turns": {"5": 90}}]})
        self.assertEqual(self.library.todo(doc), ["f1-0001", "f1-0004", "f1-0005"])
        self.read(doc)
        self.assertEqual(self.library.view(doc)["ready"], 5)
        size = lambda k: Image.open(io.BytesIO(self.library.view_picture(doc, k))).size
        self.assertEqual(size("f1-0001"), (2400, 3360))  # sharp on the screen, whatever the model reads
        self.assertGreater(size("f1-0005")[0], size("f1-0005")[1])  # turned
        self.library.page(doc, "f1-0004")["record"]["body"] = [0.1, 0.9]  # without header and footer
        self.assertEqual(size("f1-0004"), (2400, 2688))
        self.assertEqual(self.library.page(doc, "f1-0002")["text"], "က")

    def test_cover_and_details_of_the_book(self):
        doc = self.library.create()
        self.add(doc, "a.png", picture("red"))
        self.add(doc, "b.png", picture("blue"))
        color = lambda data: Image.open(io.BytesIO(data)).getpixel((5, 5))
        doc.pop("book", None)  # a document from before there were covers
        self.assertEqual(self.library.about(doc), {"title": "a", "author": "", "language": "mnw", "year": "", "cover": "first", "own": ""})
        self.assertGreater(color(self.library.cover(doc))[0], 200)
        with self.assertRaises(ValueError):
            self.library.set_about(doc, {"cover": "own"})  # there is no picture yet
        with self.assertRaises(Refused):
            self.library.set_about(doc, {"year": "about 1990"})

        sent = self.root / "sent"
        sent.write_bytes(picture("green", (3000, 6000)))
        self.library.set_cover(doc, sent)
        self.library.set_about(doc, {"title": "လိက် မန်", "author": " Saik ", "language": "en", "year": "၂၀၁၅"})
        again = Library(self.root)
        about = again.about(again.get(doc["id"]))
        self.assertTrue(about.pop("own"))
        self.assertEqual(about, {"title": "လိက် မန်", "author": "Saik", "language": "en", "year": "2015", "cover": "own"})
        self.assertGreater(color(again.cover(doc))[1], 100)
        self.assertEqual(Image.open(io.BytesIO(again.cover(doc))).size, (1280, 2560))
        sent.write_bytes(b"text")
        with self.assertRaises(Refused):
            self.library.set_cover(doc, sent)
        self.library.set_about(doc, {"cover": "none"})
        self.assertEqual(self.library.cover(doc), b"")

    def test_the_first_page_is_the_cover_also_when_it_is_not_read_and_when_it_is_turned(self):
        doc = self.document("a.png")
        self.library.configure(doc, {"files": [{"id": "f1", "chosen": "1", "turns": {"1": 90}}]})
        self.assertEqual(Image.open(io.BytesIO(self.library.cover(doc))).size, (420, 300))

    def test_browser_requests(self):
        self.engine.start()
        server = app.serve(self.library, self.engine, 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_address[1]}"

        def ask(path, body=None, headers={"X-Mon-Feedback": "1"}):
            data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
            with urllib.request.urlopen(urllib.request.Request(url + path, data, headers)) as r:
                return r.read(), r.headers

        for path in ("/", "/app.js", "/app.css", "/words.js", "/font/text"):
            self.assertTrue(ask(path)[0])
        doc = json.loads(ask("/upload?name=" + quote("မန်.png"), picture())[0])
        self.assertEqual(doc["title"], "မန်")
        ask("/start", {"doc": doc["id"]})
        for _ in range(100):
            if json.loads(ask(f"/doc?doc={doc['id']}")[0])["state"] == "done":
                break
            time.sleep(0.05)
        self.assertTrue(ask(f"/image?doc={doc['id']}&key=f1-0001")[0].startswith(b"\xff\xd8"))
        sent = {"doc": doc["id"], "format": "txt", "name": "က/ခ", "keys": ["f1-0001"], "new_pages": False}
        data, headers = ask("/export", sent)
        self.assertEqual((data.decode().strip(), unquote(headers["X-File-Name"])), (TEXT, "က ခ.txt"))
        cover = json.loads(ask(f"/upload?cover=1&name=c.png&doc={doc['id']}", picture("blue"))[0])
        self.assertEqual((cover["book"]["cover"], len(cover["files"])), ("own", 1))
        self.assertTrue(ask(f"/cover?doc={doc['id']}")[0].startswith(b"\xff\xd8"))
        data, _ = ask("/export", {**sent, "format": "epub", "book": {"title": "က", "year": "၁၉၉၀"}})
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            self.assertIn("OEBPS/cover.jpg", z.namelist())
            self.assertIn("<dc:date>1990</dc:date>", z.read("OEBPS/content.opf").decode())
        for path, body, headers, status in [
                ("/export", {**sent, "book": {"year": "x"}}, {"X-Mon-Feedback": "1"}, 400),
                ("/start", {"doc": doc["id"]}, {}, 403), ("/", None, {"Host": "evil.example"}, 403),
                (f"/image?doc={doc['id']}&key=../document", None, {}, 404), ("/thumb?doc=../x&file=f1&page=1", None, {}, 404),
                ("/export", {**sent, "keys": []}, {"X-Mon-Feedback": "1"}, 400), ("/nothing", {"doc": doc["id"]}, {"X-Mon-Feedback": "1"}, 404),
                ("/upload?name=a.txt", b"text", {"X-Mon-Feedback": "1"}, 400)]:
            with self.assertRaises(urllib.error.HTTPError) as e:
                ask(path, body, headers)
            self.assertEqual(e.exception.code, status, path)
            e.exception.close()
        self.assertEqual(len(self.library.docs), 1)  # the refused file left no empty document


class ExportTest(unittest.TestCase):
    book = export.Book("မန် <1> & 2", "Saik", [("1", [(True, "ခေါင်း & <b>"), (False, "က\nခ (Mon) ဂှ်")]), ("2", []), ("3", [(False, "ဥဒါန်\x0b →")])])

    def test_word_and_epub_are_whole(self):
        for kind, text_file in (("docx", "word/document.xml"), ("epub", "OEBPS/text0001.xhtml")):
            data, _ = export.write(self.book, kind)
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                self.assertIsNone(z.testzip())
                for n in z.namelist():
                    if n.endswith((".xml", ".rels", ".xhtml", ".opf", ".ncx")):
                        xml.dom.minidom.parseString(z.read(n))
                self.assertIn("ခေါင်း &amp; &lt;b&gt;", z.read(text_file).decode())
        self.assertEqual(z.infolist()[0].filename, "mimetype")
        self.assertEqual(z.infolist()[0].compress_type, zipfile.ZIP_STORED)

    def test_cover_and_details_are_in_every_file(self):
        book = export.Book("မန် & 1", "Saik <a>", self.book.pages, language="my", year="2015", cover=picture(kind="JPEG"))
        files = {k: export.write(book, k)[0] for k in ("docx", "epub", "pdf")}
        for kind, about, image in (("docx", ("docProps/core.xml", "docProps/custom.xml", "word/document.xml"), "word/media/cover.jpg"),
                                   ("epub", ("OEBPS/content.opf", "OEBPS/cover.xhtml"), "OEBPS/cover.jpg")):
            with zipfile.ZipFile(io.BytesIO(files[kind])) as z:
                texts = "".join(z.read(n).decode() for n in about)
                for n in about:
                    xml.dom.minidom.parseString(z.read(n))
                self.assertEqual(z.read(image), book.cover)
            for part in ("မန် &amp; 1", "Saik &lt;a&gt;", "<dc:language>my</dc:language>", "2015"):
                self.assertIn(part, texts, kind)
        self.assertIn(book.cover, files["pdf"])
        for part in ("<rdf:li>my</rdf:li>", "<rdf:li>2015</rdf:li>", "/Lang (my)", "Saik &lt;a&gt;", "/Count 3"):
            self.assertIn(part.encode(), files["pdf"])
        self.assertNotIn(b"/Cover", export.write(self.book, "pdf")[0])
        self.assertEqual(export.write(book, "txt"), export.write(self.book, "txt"))

    def test_tables_stay_tables(self):
        text = "| က | ခ & <i> |\n| ဂ |  |\n| ဃ | " + "ပ္ဍဲကြဴနူဂှ် " * 60 + "|"
        book = export.Book("t", "", [("1", [(False, text), (False, "စ")]), ("2", [(False, text)])])
        for kind, file, row, cell in (("docx", "word/document.xml", "<w:tr>", "<w:tc>"), ("epub", "OEBPS/text0001.xhtml", "<tr>", "<td>")):
            with zipfile.ZipFile(io.BytesIO(export.write(book, kind)[0])) as z:
                page = z.read(file).decode()
            xml.dom.minidom.parseString(page)
            tables = 2 if kind == "docx" else 1
            self.assertEqual((page.count(row), page.count(cell)), (3 * tables, 6 * tables))
        pdf = export.Pdf(book)
        rows = export.table_rows(text)
        self.assertLessEqual(sum(pdf.columns(rows, 400)), 400.01)
        self.assertLess(pdf.columns(rows, 400)[0], 40)
        self.assertEqual(pdf.columns([["က", "ခ"]], 400), [pdf.width(t, export.SIZE) + 2 * export.PAD + 1 for t in "ကခ"])
        self.assertGreaterEqual(len(pdf.pages) if pdf.write() else 0, 2)

    def test_bold_and_italic(self):
        text = "က <b>and,</b> <b><i>ပ္ဍဲ</i></b>\n<i>or</i> 1 <b> 2"
        table = "| <b>ဂ</b> | ဃ |"
        book = export.Book("t", "", [("1", [(True, "<i>ခ</i> ဂ"), (False, text), (False, table)])])
        self.assertEqual(export.write(book, "txt")[0].decode(), "[1]\n\nခ ဂ\n\nက and, ပ္ဍဲ\nor 1 <b> 2\n\n| ဂ | ဃ |\n")
        part = lambda kind, file: zipfile.ZipFile(io.BytesIO(export.write(book, kind)[0])).read(file).decode()
        word, page = part("docx", "word/document.xml"), part("epub", "OEBPS/text0001.xhtml")
        xml.dom.minidom.parseString(word)
        xml.dom.minidom.parseString(page)
        self.assertEqual((word.count("<w:b/><w:bCs/>"), word.count("<w:i/><w:iCs/>"), word.count("<w:br/>")), (3, 3, 1))
        self.assertIn("<b>and,</b> <b><i>ပ္ဍဲ</i></b><br/><i>or</i> 1 &lt;b&gt; 2", page)
        self.assertIn("<td><b>ဂ</b></td>", page)
        self.assertIn(">ခ ဂ</a>", part("epub", "OEBPS/nav.xhtml"))
        pdf = export.Pdf(book)
        pdf.write()
        drawn = "\n".join(pdf.pages[0])
        self.assertEqual((drawn.count("2 Tr"), drawn.count(" 0 Tr"), drawn.count("1 0 0.2 1")), (3, 3, 3))
        self.assertEqual(pdf.outline[0][0], "ခ ဂ")
        lines = pdf.styled_lines("<b>" + "ပ္ဍဲကြဴနူဂှ် " * 40 + "</b>x\n\nx", 12, 300)
        self.assertTrue(all(b for l in lines[:-3] for b, _, _ in l))
        self.assertEqual(lines[-2:], [[], [(False, False, "x")]])

    def test_the_font_in_word_can_be_restored(self):
        import uuid
        key, font = uuid.uuid4(), export.FONT.read_bytes()
        self.assertNotEqual(export.hidden_font(font, key)[:32], font[:32])
        self.assertEqual(export.hidden_font(export.hidden_font(font, key), key), font)

    @unittest.skipUnless(shutil.which("pdftotext"), "needs poppler")
    def test_pdf_gives_the_text_back(self):
        import subprocess
        data, missing = export.write(self.book, "pdf")
        self.assertEqual(missing, "→")
        done = subprocess.run(["pdftotext", "-", "-"], input=data, capture_output=True)
        self.assertEqual(done.stderr, b"")
        text = done.stdout.decode()
        for part in ("ခေါင်း & <b>", "ခ (Mon) ဂှ်", "ဥဒါန်", "\f"):
            self.assertIn(part, text)

    def test_long_lines_are_broken_and_nothing_is_lost(self):
        pdf = export.Pdf(self.book)
        text = "ပ္ဍဲကြဴနူဂှ်တဳလမၞုံပိုဉ်ကျာ်တြဲ၊ " * 12 + "x" * 200
        lines = pdf.lines(text, 12, 300)
        self.assertEqual("".join(lines).replace(" ", ""), text.replace(" ", ""))
        self.assertLess(max(pdf.width(l, 12) for l in lines), 303)
        self.assertFalse([l for l in lines if l[0] in "၊။"])

    def test_letters_are_stacked_after_english_words(self):
        pdf = export.Pdf(self.book)
        glyphs = lambda t: [g for face, part in pdf.runs(t) for g, *_ in face.shape(part)]
        mon = "တ္ၚဲဒှ်ကျာ် ဗီုသ္ပဝတ်ကၠေံ"
        for before in ("BUDDHA ", "3.HINDUISM ", "1. (", "“"):
            self.assertEqual(glyphs(before + mon), glyphs(before) + glyphs(mon), before)
        self.assertEqual(glyphs(mon + " Buddha"), glyphs(mon + " ") + glyphs("Buddha"))

    def test_file_names(self):
        self.assertEqual(export.file_name(' a/b:"c".pdf ', "pdf"), "a b c.pdf")
        self.assertEqual(export.file_name("...", "txt"), "mon-ocr.txt")
        self.assertLessEqual(len(export.file_name("က" * 300, "docx").encode()), 255)


if __name__ == "__main__":
    unittest.main()
