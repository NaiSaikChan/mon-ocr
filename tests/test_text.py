"""Mon spelling rules agreed with the project owner."""

import unittest

from monocr.text import has_mon_specific, html_tables, marked, normalize, plain, styled, syllables, table_html, table_rows, table_text


class TextTest(unittest.TestCase):
    def test_wa_and_zero(self):
        for wrong, right in {"ပ၀ါ": "ပဝါ", "၂ဝ၁၂": "၂၀၁၂", "(၆ဝ)": "(၆၀)", "၁ဝဝ": "၁၀၀", "ဘ၀": "ဘဝ"}.items():
            self.assertEqual(normalize(wrong), right)

    def test_jha(self):
        self.assertEqual(normalize("ဇျာ"), "ၛာ")

    def test_mark_order_and_doubles(self):
        self.assertEqual(normalize("ဒ်ှ"), "ဒှ်")
        self.assertEqual(normalize("ဂှ််"), "ဂှ်")

    def test_marks_of_a_syllable_have_one_order(self):
        for read, right in (("\u1005\u103e\u103a\u1031\u102c", "\u1005\u103e\u1031\u102c\u103a"), ("\u1015\u1031\u103e\u102c\u103a", "\u1015\u103e\u1031\u102c\u103a"),
                            ("\u101b\u103e\u1031\u103a", "\u101b\u103e\u103a\u1031"), ("\u101b\u103e\u103a\u1031", "\u101b\u103e\u103a\u1031"), ("\u1000\u103a\u103b\u102c\u1038", "\u1000\u103a\u103b\u102c\u1038")):
            self.assertEqual(normalize(read), right)

    def test_final_nga_with_a_tone_mark_is_burmese(self):
        for wrong, right in {"မၚ်းသည်": "မင်းသည်", "ခွၚ့်": "ခွင့်", "ခွၚ့်": "ခွင့်", "ကျောၚ်း": "ကျောင်း"}.items():
            self.assertEqual(normalize(wrong), normalize(right))
            self.assertNotIn("ၚ", normalize(wrong))
        for mon in ("ဍုၚ်မန်", "မ္ၚး", "ဇ္ၚး", "ဗ္ၚ"):  # no asat, or no tone mark
            self.assertEqual(normalize(mon), mon)

    def test_space_beside_brackets_and_english(self):
        for wrong, right in {
            "သၟာဆတ္တာ(သၟာခေပ်သော်)ဂှ်": "သၟာဆတ္တာ (သၟာခေပ်သော်) ဂှ်",
            "ဗီုရုပ်PHOTOဒးဒးရးရးမွဲဗီု": "ဗီုရုပ် PHOTO ဒးဒးရးရးမွဲဗီု",
            "ကြိယာ(verb)မန်": "ကြိယာ (verb) မန်",
            "ပါဠိ(၃)ဝါ": "ပါဠိ (၃) ဝါ",
            "ဂကောံB2ဂှ်": "ဂကောံ B2 ဂှ်",
        }.items():
            self.assertEqual(normalize(wrong), right)
            self.assertEqual(normalize(right), right)
        for same in ("(မန်)။", "၁(က)", "“(မန်)”", "OK။", "word(s)", "(က)၊ (ခ)", "မန်-English"):
            self.assertEqual(normalize(same), same)

    def test_vowel_au_marks_mon_text(self):
        self.assertTrue(has_mon_specific("ကဵု"))
        self.assertFalse(has_mon_specific("ကို"))

    def test_syllables_keep_the_text(self):
        for t in ("အခိၚ်ဂှ်ဒှ်အာယုက်ကီုရ", "ဗုဒ္ဓ", "လောကုတ္တဵု"):
            self.assertEqual("".join(syllables(t)), t)
        self.assertEqual(syllables("အခိၚ်ဂှ်"), ["အ", "ခိၚ်", "ဂှ်"])

    def test_bold_and_italic(self):
        text = "a <b>က</b><b><i>ခ</i></b> <i>ဂ</i>\n<b> 1 < 2"
        self.assertEqual(styled(text)[:4], [(False, False, "a "), (True, False, "က"), (True, True, "ခ"), (False, False, " ")])
        self.assertEqual((marked(styled(text)), plain(text)), (text, "a ကခ ဂ\n<b> 1 < 2"))
        self.assertEqual(marked([(True, False, " a\nb "), (True, False, "c | d")]), " <b>a</b>\n<b>b c</b> | <b>d</b>")

    def test_tables(self):
        rows = [["က", "ခ <b>"], ["", "a & b"]]
        self.assertEqual(table_rows(table_text(rows)), rows)
        self.assertIsNone(table_rows("| က | ခ |\nဂ"))
        self.assertEqual(table_rows("| က |\n| ခ | ဂ |"), [["က", ""], ["ခ", "ဂ"]])
        read = lambda out: table_text(rows) if (rows := table_rows(html_tables(out).replace("</p>", ""))) else None
        self.assertEqual(read("<table><tbody><tr><th>က</th><td>ခ<br>ဂ</td></tr></tbody></table>"), "| က | ခ ဂ |")
        self.assertEqual(read("<table><tr><td>က<td>ခ"), "| က | ခ |")  # an answer that was cut off
        self.assertIn("ခ &lt;b&gt;", table_html(rows))
        self.assertEqual(html_tables("<p>စ</p>"), "<p>စ</p>")



if __name__ == "__main__":
    unittest.main()
