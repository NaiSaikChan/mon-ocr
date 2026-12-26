import unittest

import numpy as np
from PIL import Image

from monocr import margins, read_pdf
from monocr.read_pdf import Pace, chosen, distance, expected, halves, without_running_lines


def printed(rng, page, y, x0, x1, height=20):
    """Something that looks like a line of words: random strokes."""
    page[y:y + height, x0:x1] = np.where(rng.random((height, x1 - x0)) < 0.45, 0, 255)


def book(pages=8):
    """Pages with the same title at the top, a page number at the bottom, and text that differs."""
    title = np.random.default_rng(1)
    head = np.full((20, 200), 255)
    printed(title, head, 0, 0, 200)
    out = {}
    for n in range(1, pages + 1):
        rng = np.random.default_rng(100 + n)
        page = np.full((1000, 700), 255)
        page[60 + n % 3:80 + n % 3, 250:450] = head
        for y in range(120, 880, 40):
            printed(rng, page, y, 80, 620)
        printed(rng, page, 930, 340, 360)
        out[n] = page.astype(np.uint8)
    return out


class MarginTest(unittest.TestCase):
    def test_header_and_page_number_are_left_out(self):
        for top, bottom in margins.bodies(book()).values():
            self.assertTrue(0.08 < top < 0.12, top)
            self.assertTrue(0.90 < bottom < 0.93, bottom)

    def test_text_at_the_edge_stays(self):
        pages = book()
        for n, page in pages.items():
            page[40:100] = page[900:] = 255
        self.assertEqual(set(margins.bodies(pages).values()), {(0.0, 1.0)})

    def test_a_line_that_comes_back_once_is_text(self):
        pages = book()
        for n in pages:
            pages[n][40:100] = pages[n][900:] = 255
        pages[3][120:140] = pages[4][120:140]
        self.assertEqual(margins.bodies(pages)[3], (0.0, 1.0))

    def test_one_page_and_empty_pages(self):
        self.assertEqual(margins.bodies({1: book(1)[1]}), {1: (0.0, 1.0)})
        self.assertEqual(margins.bodies({1: np.full((1000, 700), 255, np.uint8)}), {1: (0.0, 1.0)})


class TextTest(unittest.TestCase):
    def test_running_lines(self):
        title = "ဝၚ်မန်မွဲစံၚ် သၞံၚ်ပိဍောၚ်"
        texts = {1: f"၈ {title}\n\nက\n\nခ", 2: f"{title} ၉\n\nဂ", 3: f"၁၀ {title}\nဃ", 4: "စ\n\n- ၁၁ -"}
        out, gone = without_running_lines(texts)
        self.assertEqual(out, {1: "က\n\nခ", 2: "ဂ", 3: "ဃ", 4: "စ"})
        self.assertEqual(gone[2], [f"{title} ၉"])

    def test_an_edge_that_was_cut_keeps_its_number(self):
        texts = {1: "၁\n\nက\n\n၂"}
        self.assertEqual(without_running_lines(texts, clean={1: (True, False)})[0], {1: "၁\n\nက"})

    def test_page_numbers(self):
        self.assertEqual(chosen("3,1-2", 9), [1, 2, 3])
        self.assertEqual(chosen("", 3), [1, 2, 3])
        for wrong in ("0", "5-3", "1-10", "x"):
            with self.assertRaises(SystemExit):
                chosen(wrong, 9)


class CheckTest(unittest.TestCase):
    def test_skipped_text_is_found_from_the_other_pages(self):
        records = {n: {"status": "read", "read": 1200 + n, "inside": 1000, "bad": ""} for n in range(12)}
        usual = expected(records)
        self.assertLess(distance(records[5], usual), 0.01)
        self.assertGreater(distance({"read": 1000, "inside": 1000}, usual), read_pdf.OFF)

    def test_text_that_does_not_fit_the_picture_is_not_used(self):
        self.assertIsNone(expected({n: {"status": "read", "read": 500 + 90 * n, "inside": 1000, "bad": ""} for n in range(12)}))
        self.assertIsNone(expected({1: {"status": "read", "read": 500, "inside": 1000, "bad": ""}}))
        self.assertEqual(distance({"read": 5}, None), 0)

    def test_halves_do_not_cut_through_a_line(self):
        page = book(1)[1]
        parts = halves(Image.fromarray(page).convert("RGB"))
        self.assertEqual(sum(p.height for p in parts), 1000)
        for p in parts:
            self.assertTrue((np.asarray(p)[[0, -1]] == 255).all())

    def test_print_from_the_other_side_becomes_white(self):
        page = np.full((400, 300), 200, np.uint8)
        page[50:150:4] = 20  # print
        page[200:300:4] = 130  # shows through
        clean = np.asarray(read_pdf.without_show_through(Image.fromarray(page)).convert("L"))
        self.assertTrue((clean[50:150:4] < 10).all() and (clean[200:] == 255).all() and clean[2, 2] == 255)

    def test_two_columns_are_cut_between_them(self):
        page = book(1)[1]
        page[:, 330:370] = 255
        left, right = halves(Image.fromarray(page).convert("RGB"))
        self.assertTrue(330 <= left.width <= 370 and left.height == right.height == 1000)


class LoopTest(unittest.TestCase):
    def test_a_loop_ends_and_a_finished_page_does_not_count_as_one(self):
        import torch
        from monocr.data import EOS_ID
        from monocr.model import LoopStop
        pad = 0
        loop = [5, 6, 7] * 200
        text = list(range(10, 610))
        finished = text[:150] + [EOS_ID] + [pad] * 449
        ids = torch.tensor([loop, text, finished])
        stop = LoopStop(3, pad)
        for _ in range(500):
            done = stop(ids, None)
        self.assertEqual(done.tolist(), [True, False, False])
        self.assertEqual(stop.hit, [True, False, False])


class PaceTest(unittest.TestCase):
    def test_grows_when_it_is_faster(self):
        p = Pace()
        p.note(4, 1000, 10, 0)
        self.assertEqual(p.size, 8)
        p.note(8, 2000, 15, 0)
        self.assertEqual(p.size, 8)

    def test_goes_back_and_stays_when_memory_is_full_or_it_is_slower(self):
        for seconds, swap in ((15, 3000), (30, 0)):
            p = Pace()
            p.note(4, 1000, 10, 0)
            p.note(8, 2000, seconds, swap)
            self.assertEqual(p.size, 4)
            p.note(4, 1000, 10, 0)
            self.assertEqual(p.size, 4)


if __name__ == "__main__":
    unittest.main()
