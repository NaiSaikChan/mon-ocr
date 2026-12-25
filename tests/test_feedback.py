import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from PIL import Image

from monocr import feedback
from monocr.read_page import to_text

READ = "ဂလာန်ညးမကဵု ဇြဟတ်\n\nလိက်အုပ်ဏံ ထေက်ကဵုဒးဗီုပ္တိတ် <b> page {n}"


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.out = self.root / "output"
        (self.root / "input" / "pages" / "test").mkdir(parents=True)
        (self.root / "input" / "real").mkdir()
        self.out.mkdir()
        self.tests = []
        for module, name, value in [(feedback, "INPUT", self.root / "input"), (feedback, "ROOT", self.root),
                                    (feedback, "FOLDER", self.root / "input" / "feedback"),
                                    (feedback, "real_pages", lambda split: self.tests)]:
            patch = mock.patch.object(module, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def page(self, n: int, text: str | None = None) -> Path:
        img = self.out / f"page{n}.png"
        Image.new("L", (40 + n, 50), 255).save(img)
        img.with_suffix(".txt").write_text((text or READ.replace("{n}", str(n))) + "\n", encoding="utf-8")
        return img

    def test_changes_are_whole_syllables(self):
        self.assertEqual([c for c in feedback.changes("ကၠာ သင်", "ကၠာ သၚ်") if c[0] != "equal"], [("replace", "သင်", "သၚ်")])
        self.assertEqual(feedback.changes_html("က <b>", "က <i>"), "က &lt;<del>b</del><ins>i</ins>&gt;")
        self.assertEqual(feedback.changes_html("သင် သၚ် မင်း", "သင် သၚ် မင်း"), "သ<u>င်</u> သၚ် မင်း")  # the two look the same in print

    def test_only_checked_pages_are_used_and_every_fifth_is_for_testing(self):
        for n in range(11):
            self.page(n, f"{n} " + "ကခဂဃၚစဆဇၛဉဋဌဍဎဏတထဒဓနပဖဗဘမယရလဝသဟ"[n:] * 2)
        store = feedback.Store(self.out)
        ids = sorted(store.pages, key=lambda i: store.pages[i]["sha256"])
        for i in ids[:10]:
            store.save(i, f"{i} {store.pages[i]['read'][::-1]}", True)
        store.save(ids[10], "not finished", False)
        with mock.patch.object(feedback, "held_out", dict):
            self.assertEqual((len(feedback.pages("train")), len(feedback.pages("test"))), (8, 2))
        self.assertEqual(feedback.summary(feedback.entries())["drafts"], 1)

    def test_label_keeps_what_the_reader_wrote(self):
        self.page(1)
        store = feedback.Store(self.out)
        (page_id,) = store.pages
        store.save(page_id, "ပ၀ါ\nဂ <1>\n\n\n\nဃ ", True)
        (_, label), = feedback.pages("train")
        self.assertEqual(label, "<p>ပဝါ<br>ဂ &lt;1&gt;</p><p>ဃ</p>")
        self.assertEqual(to_text(label), feedback.entries()[0]["text"])

    def test_work_is_kept_after_a_restart(self):
        img = self.page(1)
        store = feedback.Store(self.out)
        (page_id,) = store.pages
        store.save(page_id, "မန်", True)
        store.save(page_id, "မန် ၁", False)  # edited again: no longer checked
        img.unlink()
        img.with_suffix(".txt").write_text("a newer reading", encoding="utf-8")
        page = feedback.Store(self.out).pages[page_id]
        self.assertEqual((page["text"], page["status"], page["read"]), ("မန် ၁", "draft", READ.replace("{n}", "1")))
        self.assertEqual(feedback.pages("train"), [])
        self.assertIn("မန်", (feedback.FOLDER / "history.jsonl").read_text(encoding="utf-8"))
        with self.assertRaises(ValueError):
            store.save(page_id, " \n", False)

    def test_test_material_is_never_trained_on(self):
        long = "ဂွံဗှ်ကေတ်လိက် ဂကူမန်ကဵုဗုဒ္ဓသာသနာ တုဲ အဲဍိက်မိပ်စိုတ် မြဟ်စိုတ်တဴဗွဲမလောန် မူဟိုတ်လဵု"
        self.page(1, f"က {long} ခ")   # another scan of a page whose crop is a test image
        same = self.page(2, "ဒုတိယ")
        (self.root / "input" / "real" / "0001.txt").write_text(long.replace("မြဟ်", "မြတ်"), encoding="utf-8")
        self.tests = [(same, "ဒုတိယ")]
        store = feedback.Store(self.out)
        self.assertEqual((len(store.pages), store.for_testing), (1, 1))
        (page_id,) = store.pages
        self.assertIn("0001.txt", store.save(page_id, store.pages[page_id]["read"], True))
        self.assertEqual(feedback.pages("train"), [])

    def test_source_written_by_the_page_command(self):
        img = self.root / "scan.jpg"
        Image.new("L", (9, 9)).save(img)
        txt = self.out / "scan.txt"
        feedback.note_source(txt, img, "page")
        self.assertEqual(feedback.find_image(txt), (img, "page"))

    def test_browser_requests(self):
        self.page(1)
        store = feedback.Store(self.out)
        (page_id,) = store.pages
        server = feedback.serve(store, 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_address[1]}"

        def ask(path, body=None, **headers):
            request = urllib.request.Request(url + path, body and json.dumps(body).encode(), headers)
            with urllib.request.urlopen(request) as r:
                return r.read()

        self.assertIn(b"<!doctype html>", ask("/"))
        self.assertEqual(json.loads(ask("/pages"))["pages"][0]["status"], "new")
        self.assertTrue(ask(f"/image?id={page_id}").startswith(b"\x89PNG"))
        body = {"id": page_id, "text": "မန် <script>", "checked": True}
        saved = json.loads(ask("/save", body, **{"X-Mon-Feedback": "1"}))
        self.assertEqual(saved["status"], "checked")
        self.assertNotIn("<script>", saved["changes"])
        for path, sent, headers, status in [("/save", body, {}, 403), ("/", None, {"Host": "evil.example"}, 403),
                                            ("/image?id=../x", None, {}, 404),
                                            ("/save", {**body, "id": "x"}, {"X-Mon-Feedback": "1"}, 400)]:
            with self.assertRaises(urllib.error.HTTPError) as e:
                ask(path, sent, **headers)
            self.assertEqual(e.exception.code, status)
            e.exception.close()


if __name__ == "__main__":
    unittest.main()
