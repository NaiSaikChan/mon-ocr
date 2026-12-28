import random
import re
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageFont

from monocr import render, render_page
from monocr.config import INPUT

FONT = next((INPUT / "fonts").glob("Pyidaungsu*.ttf"), None) or next((INPUT / "fonts").glob("*.ttf"))


def ink(style):
    canvas = Image.new("L", (400, 200), 0)
    render.draw_text(canvas, (60, 120), "စိုတ်", ImageFont.truetype(str(FONT), 60), style)
    return np.asarray(canvas).astype(float)


class Styles(unittest.TestCase):
    def test_smear_thickens_to_the_right_only(self):
        plain, bold = ink(None), ink(("smear", 4.0))
        self.assertGreater(bold.sum(), plain.sum() * 1.15)
        rows = lambda a: np.flatnonzero(a.max(1) > 128)[[0, -1]].tolist()
        columns = lambda a: np.flatnonzero(a.max(0) > 128)[[0, -1]].tolist()
        self.assertEqual(rows(bold), rows(plain))
        self.assertAlmostEqual(columns(bold)[0], columns(plain)[0], delta=1)
        self.assertAlmostEqual(columns(bold)[1], columns(plain)[1] + 4, delta=1)

    def test_slant_keeps_the_place_on_the_line(self):
        plain, italic = ink(None), ink(("slant", 0.2))
        self.assertAlmostEqual(italic.sum() / plain.sum(), 1, delta=0.05)
        middle = lambda a: (a.sum(0) * np.arange(a.shape[1])).sum() / a.sum()
        self.assertAlmostEqual(middle(italic), middle(plain), delta=10)

    def test_no_text_is_lost(self):
        text = "စၞောန်ထ္ၜးကဵု ခံၚ်"
        for seed in range(50):
            runs = render.styled_runs(random.Random(seed), text, 30)
            self.assertEqual("".join(t for t, _ in runs), text)
            self.assertEqual(sum(s is not None for _, s in runs), 1)


class Pages(unittest.TestCase):
    def test_labels_of_tables(self):
        self.assertEqual(render_page.esc("| က | <b> |\n| | ခ |"), "<table><tr><td>က<td>&lt;b&gt;<tr><td><td>ခ</table>")
        self.assertEqual(render_page.esc("က\nခ"), "<p>က<br>ခ</p>")
        self.assertEqual(render_page.page_target("စ\nဆ\n\n| က | ခ |\n| ဂ | ဃ |"), "<p>စ</p><p>ဆ</p><table><tr><td>က<td>ခ<tr><td>ဂ<td>ဃ</table>")

    def test_some_pages_are_shown_smaller(self):
        recs = [{"id": f"p{i}", "task": "page", "size": [1000, 1400], "up": 1.195} for i in range(400)]
        out = render_page.vary_size(recs + [{"id": "l", "task": "line", "size": [500, 40]}], 0.35)
        self.assertNotIn("up", out[-1])
        other = [r["up"] for r in out[:-1] if r["up"] != 1.195]
        self.assertTrue(100 < len(other) < 180)
        self.assertTrue(all(1_090_000 < u * u * 1_400_000 < 2_010_000 for u in other))

    def test_repetitive_text_exchanges_whole_phrases(self):
        pool = ["က ခ", "ဂ ဃ", "စ ဇ"]
        t = render_page.repetitive(random.Random(1), 300, pool)
        self.assertGreaterEqual(len(t), 290)
        self.assertEqual(re.sub("[။၊ပ ]|" + "|".join(pool), "", t), "")

    def test_unusual_pages(self):
        from fontTools.ttLib import TTFont
        font = {"path": str(FONT), "family": "x", "cmap": set(TTFont(str(FONT), lazy=True).getBestCmap())}
        lines = ["ကောန်ဍုၚ် ဂမၠိုၚ် ဟီုလဴ မံၚ်ရ", "သၟိၚ်ဂိတု ကျောဝ် ဗဵုမံၚ် မၞး", "လိက်မန် ပ္ဍဲဘာ ဂှ်ရ"]
        setup = dict(fonts=[font], latin=[str(FONT)], lines=lines, en=["one two three four five"], my=["က ခ"],
                     syllables=["က"], random_share=0, cfg={"unusual_share": 1.0})
        kinds = set()
        with mock.patch.dict(render_page.G, setup, clear=True):
            for seed in range(60):
                p = render_page.Page(random.Random(seed), seed).build()
                kinds.add(p.kind)
                text = "\n".join(b["text"] for b in p.blocks if b["text"])
                if p.kind == "contents":  # a leader of any length is written as five signs
                    self.assertFalse(re.search(r"-{6}|\.{6}|(->){6}", text))
                if p.kind == "photo":  # lettering inside a photo is not text of the page
                    self.assertTrue(any(b["label"] == "Image" for b in p.blocks))
                    render_page.paper(p, random.Random(seed))
        self.assertEqual(kinds, {"contents", "halves", "photo", "cries", "grid"})

    def test_dictionary_entries_that_point_to_another(self):
        setup = dict(lines=["ကောန်ဍုၚ် ဂမၠိုၚ် ဟီုလဴ မံၚ်ရ"], en=["one two three"], my=["က ခ ဂ"], random_share=0, cfg={})
        style, found = {"en": 0, "my": 1, "dictionary": True}, 0
        with mock.patch.dict(render_page.G, setup, clear=True):
            for seed in range(60):
                text = render_page.paragraph(random.Random(seed), 60, style)
                self.assertNotRegex(text, "‘’|ရှ။")
                found += "’ ရှု။" in text
        self.assertGreater(found, 5)

    def test_signs_a_font_draws_as_nothing(self):
        import tempfile
        from fontTools.ttLib import TTFont
        from monocr.render import letters_of
        self.assertIn(ord("."), letters_of(str(FONT)))
        font = TTFont(str(FONT)); glyph = font["glyf"][font.getBestCmap()[ord(".")]]
        glyph.numberOfContours = 0
        for name in ("coordinates", "flags", "endPtsOfContours", "program", "components"):
            if hasattr(glyph, name): delattr(glyph, name)
        with tempfile.TemporaryDirectory() as folder:
            font.save(f"{folder}/blank.ttf")
            found = letters_of(f"{folder}/blank.ttf")
        self.assertNotIn(ord("."), found)
        self.assertIn(ord(","), found)
        self.assertIn(ord("က"), found)

    def test_crops_named_for_training(self):
        self.assertEqual(render_page.listed("55-57 000060"), {55, 56, 57, 60})
        recs = [{"id": i, "image_path": f"/x/{i}.png", "target": "t"} for i in ("000055", "000056", "photo")]
        with mock.patch("monocr.evaluate.real_records", return_value=recs):
            self.assertEqual(render_page.real_lines({"real_lines": "55-60", "real_lines_left_out": "56"}),
                             [(Path("/x/000055.png"), "t")])
            self.assertEqual(render_page.real_lines({}), [])


if __name__ == "__main__":
    unittest.main()
