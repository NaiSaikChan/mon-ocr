"""Mon text rules: normalization, syllable breaks, labels."""

from __future__ import annotations

import html
import re
import unicodedata

# Exact prompt string Surya 2.5 sends for a cropped block (surya/inference/prompts.py).
# The model was trained on this wording: do not paraphrase it.
BLOCK_PROMPT = "OCR this block image to HTML."

# Mon-specific code points (not used in standard Burmese).
MON_SPECIFIC = {
    "ဨ": "MON E",
    "ဳ": "MON II",
    "ဴ": "MON O",
    "ၚ": "MON NGA",
    "ၛ": "MON JHA",
    "ၜ": "MON BBA",
    "ၝ": "MON BBE",
    "ၞ": "MON MEDIAL NA",
    "ၟ": "MON MEDIAL MA",
    "ၠ": "MON MEDIAL LA",
}

MYANMAR_BLOCK = range(0x1000, 0x10A0)

# Invisible characters that only add noise to OCR labels.
_INVISIBLE = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)
_DOUBLE_MARK = re.compile(r"([ါ-ှၖ-ၙၞ-ၠၢ-ၤၧ-ၭၱ-ၴႂ-ႍႏႚ-ႝ])\1+")
_SPACES = re.compile(r"[  -   　\t ]+")

# A break is allowed before a consonant / independent vowel / digit / section mark,
# unless it is stacked (preceded by virama U+1039) or killed (followed by asat U+103A
# or virama U+1039), in which case it belongs to the previous syllable.
_SYLLABLE_START = (
    r"[က-ဪဿ၀-၏ၐ-ၕၚ-ၝ]"
)
_SYLLABLE_BREAK = re.compile(rf"(?<!္)(?={_SYLLABLE_START}(?![်္]))")


def normalize(text: str) -> str:
    """Normalize one line of Unicode Mon text.

    NFC applies the canonical reordering Unicode defines for Myanmar marks
    (for example dot below U+1037 before asat U+103A), so the same visual
    syllable always gets the same label.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_INVISIBLE)
    # U+1025 + U+102E is the decomposed spelling of U+1026.
    text = text.replace("ဦ", "ဦ")
    # Medial ha is stored before asat (ဒှ် not ဒ်ှ); NFC does not reorder these two.
    text = text.replace("်ှ", "ှ်")
    # The same mark typed twice (ဂှ််, ိိ) is always a typing error.
    text = _DOUBLE_MARK.sub(r"\1", text)
    # Markdown bold/italic markers left over from copied documents.
    text = text.replace("**", "").replace("__", "")
    # Mon JHA is one letter: ဇ + medial ya is its look-alike spelling.
    text = text.replace("ဇျ", "ၛ")
    text = fix_wa_zero(text)
    text = _SPACES.sub(" ", text)
    return text.strip()


_WA, _ZERO = "ဝ", "၀"
_DIGITS_1_9 = set("၁၂၃၄၅၆၇၈၉")
_MARKS = re.compile(r"[ါ-ှၖ-ၙၞ-ၠၢ-ၤၧ-ၭၱ-ၴႂ-ႍႏႚ-ႝ]")


def _is_myanmar_letter_or_mark(c: str) -> bool:
    cp = ord(c)
    return 0x1000 <= cp <= 0x109F and not (0x1040 <= cp <= 0x1049 or 0x1090 <= cp <= 0x1099)


def fix_wa_zero(text: str) -> str:
    """ဝ (letter WA) and ၀ (digit ZERO) look the same: decide from the neighbours.

    * followed by a vowel sign / medial / asat  -> ဝ (a letter carries marks, a digit never does)
    * next to a digit ၁-၉ (through other ဝ/၀)  -> ၀  (၂ဝ၁၂ -> ၂၀၁၂, (၆ဝ) -> (၆၀))
    * next to a Myanmar letter or mark          -> ဝ  (ပ၀ါ -> ပဝါ)
    * otherwise (a lone ၀ in brackets, ...)     -> unchanged
    """
    if _WA not in text and _ZERO not in text:
        return text
    chars = list(text)
    n = len(chars)
    for i, c in enumerate(text):
        if c not in (_WA, _ZERO):
            continue
        nxt = text[i + 1] if i + 1 < n else ""
        if nxt and _MARKS.match(nxt):
            chars[i] = _WA
            continue
        j = i - 1
        while j >= 0 and text[j] in (_WA, _ZERO):
            j -= 1
        k = i + 1
        while k < n and text[k] in (_WA, _ZERO):
            k += 1
        left = text[j] if j >= 0 else ""
        right = text[k] if k < n else ""
        if left in _DIGITS_1_9 or right in _DIGITS_1_9:
            chars[i] = _ZERO
        elif (i > 0 and _is_myanmar_letter_or_mark(text[i - 1])) or (nxt and _is_myanmar_letter_or_mark(nxt)):
            chars[i] = _WA
    return "".join(chars)


def myanmar_ratio(text: str) -> float:
    letters = [c for c in text if not c.isspace()]
    if not letters:
        return 0.0
    return sum(ord(c) in MYANMAR_BLOCK for c in letters) / len(letters)


def has_mon_specific(text: str) -> bool:
    return any(c in MON_SPECIFIC for c in text)


def syllables(text: str) -> list[str]:
    """Split text without spaces into syllable-sized pieces (used for line wrapping)."""
    return [p for p in _SYLLABLE_BREAK.split(text) if p]


def to_block_target(text: str) -> str:
    """Label for a cropped text block, as Surya's block OCR writes it."""
    return f"<p>{html.escape(text, quote=False)}</p>"


def char_name(c: str) -> str:
    return unicodedata.name(c, f"U+{ord(c):04X}")
