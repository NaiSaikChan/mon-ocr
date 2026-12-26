import unittest

from monocr.language import burmese_letters
from monocr.text import clean_text


class LanguageTest(unittest.TestCase):
    def test_burmese_words_get_burmese_letters(self):
        for read, right in {
            "သၚ်တို့မကောက်ပါနှင့်။": "သင်တို့မကောက်ပါနှင့်။",
            "စစ်ချဳတက်သွား၏။": "စစ်ချီတက်သွား၏။",
            "အခွန်အတုတ်ကီုယူသော မင်း": "အခွန်အတုတ်ကိုယူသော မင်း",
            "ကနေဒါနိုၚ်ငံ": "ကနေဒါနိုင်ငံ",
        }.items():
            self.assertEqual(burmese_letters(read), right)
            self.assertEqual(clean_text(read), right)
            self.assertEqual(burmese_letters(right), right)

    def test_mon_words_stay(self):
        for t in ("ဍုၚ်မန် ဗီုကဵု သၟိၚ်ဂှ် ဟွံသေၚ်ကီုလေဝ်", "ပရေၚ်ဍုၚ်ကွာန်", "သီုဖအိုတ်", "ညးတံပတှ်ေ ဒုၚ်ဂိုၚ်ကေတ်လဝ်ဂှ်"):
            self.assertEqual(burmese_letters(t), t)

    def test_a_dictionary_line_has_both(self):
        self.assertEqual(burmese_letters("“သၟိၚ်ဂှ် ကေတ်အခေါန်” = “ထိုမင်းသည် အနိုၚ်အထက်ပြုသည်”"),
                         "“သၟိၚ်ဂှ် ကေတ်အခေါန်” = “ထိုမင်းသည် အနိုင်အထက်ပြုသည်”")

    def test_a_single_unclear_word_stays_as_it_was_read(self):
        for t in ("သၚ်", "ကိုၚ်", "ခိုၚ် (ခိုင်သည်)"):
            self.assertEqual(burmese_letters(t), t)


if __name__ == "__main__":
    unittest.main()
