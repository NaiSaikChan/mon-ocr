"""Mon spelling rules agreed with the project owner."""

import unittest

from monocr.text import has_mon_specific, normalize, syllables


class TextTest(unittest.TestCase):
    def test_wa_and_zero(self):
        for wrong, right in {"ပ၀ါ": "ပဝါ", "၂ဝ၁၂": "၂၀၁၂", "(၆ဝ)": "(၆၀)", "၁ဝဝ": "၁၀၀", "ဘ၀": "ဘဝ"}.items():
            self.assertEqual(normalize(wrong), right)

    def test_jha(self):
        self.assertEqual(normalize("ဇျာ"), "ၛာ")

    def test_mark_order_and_doubles(self):
        self.assertEqual(normalize("ဒ်ှ"), "ဒှ်")
        self.assertEqual(normalize("ဂှ််"), "ဂှ်")

    def test_vowel_au_marks_mon_text(self):
        self.assertTrue(has_mon_specific("ကဵု"))
        self.assertFalse(has_mon_specific("ကို"))

    def test_syllables_keep_the_text(self):
        for t in ("အခိၚ်ဂှ်ဒှ်အာယုက်ကီုရ", "ဗုဒ္ဓ", "လောကုတ္တဵု"):
            self.assertEqual("".join(syllables(t)), t)
        self.assertEqual(syllables("အခိၚ်ဂှ်"), ["အ", "ခိၚ်", "ဂှ်"])


if __name__ == "__main__":
    unittest.main()
