import unittest

from monocr.data import plan_batches
from monocr.evaluate import bare
from monocr.read_page import to_text
from monocr.render_page import page_target, up_factor


class PageTest(unittest.TestCase):
    def test_small_pages_are_enlarged_within_limits(self):
        self.assertEqual(up_factor(3000, 4000), 1)
        self.assertEqual(up_factor(100, 100), 2.6)
        self.assertAlmostEqual(up_factor(700, 1000) ** 2 * 700 * 1000, 2_000_000, delta=1)

    def test_paragraphs_and_lines(self):
        text = "က ခ\nဂ\n\nဃ"
        self.assertEqual(page_target(text), "<p>က ခ</p><p>ဂ</p><p>ဃ</p>")
        self.assertEqual(page_target(text, keep_lines=True), "<p>က ခ<br>ဂ</p><p>ဃ</p>")
        self.assertEqual(to_text(page_target(text, keep_lines=True)), text)

    def test_quotes_follow_the_print_and_do_not_count_in_scores(self):
        self.assertEqual(page_target('"က" <ခ>'), "<p>“က” &lt;ခ&gt;</p>")
        self.assertEqual(bare(page_target('"က" - ခ')), bare("<p>“က”</p><p>– ခ</p>"))

    def test_standalone_reader_follows_the_same_rules(self):
        from mon_ocr import plain_page
        for t in ("<p>မၚ်းသည်(verb)ဂှ်<br>ဗီုရုပ်PHOTOဒး</p><p>ဍုၚ်မန် ၁(က)။</p>", "<p>ကဲာB2ဂှ်</p>"):
            self.assertEqual(plain_page(t), to_text(t))

    def test_token_budget(self):
        recs = [{"tokens": 100 + (i * 37) % 900, "i": i} for i in range(503)]
        plan = plan_batches(recs, 24, "a", 3000)
        self.assertEqual(sorted(r["i"] for b in plan for r in b), list(range(503)))
        self.assertTrue(all(len(b) <= 24 and len(b) * max(r["tokens"] for r in b) <= 3000 for b in plan))


if __name__ == "__main__":
    unittest.main()
