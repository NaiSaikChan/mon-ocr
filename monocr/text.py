"""Mon text rules: normalization, syllable breaks, labels."""

from __future__ import annotations

import html
import re
import unicodedata
from itertools import groupby

from .language import burmese_letters

# Exact prompt string Surya 2.5 sends for a cropped block (surya/inference/prompts.py).
# The model was trained on this wording: do not paraphrase it.
BLOCK_PROMPT = "OCR this block image to HTML."

# Mon-specific code points (not used in standard Burmese).
MON_SPECIFIC = {
    "ဨ": "MON E",
    "ဳ": "MON II",
    "ဴ": "MON O",
    "ဵ": "MON AU",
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
    # Medial ha is stored before asat (U+103E, then U+103A); NFC does not reorder these two.
    text = text.replace("်ှ", "ှ်")
    text = ordered(text)
    # The same mark typed twice in a row is always a typing error.
    text = _DOUBLE_MARK.sub(r"\1", text)
    # Markdown bold/italic markers left over from copied documents.
    text = text.replace("**", "").replace("__", "")
    # Mon JHA (U+105B) is one letter: JA + medial YA is its look-alike spelling.
    text = text.replace("ဇျ", "ၛ")
    text = fix_wa_zero(text)
    text = spacing(burmese_letters(burmese_nga(text)))
    text = _SPACES.sub(" ", text)
    return text.strip()


def ordered(text: str) -> str:
    """The marks of a syllable in the order that fonts expect.

    The asat comes last when there is an AA (စှော်), and before the E when there is none (ရှ်ေ): after a bare E,
    Pyidaungsu and Padauk draw a dotted circle.
    """
    text = re.sub("\u1031([\u103b-\u103e\u105e-\u1060]+)", "\\1\u1031", text)
    text = re.sub("\u103a\u1031([\u102b\u102c])", "\u1031\\1\u103a", text)
    text = re.sub("\u1031\u103a([\u102b\u102c])", "\u1031\\1\u103a", text)
    return text.replace("\u1031\u103a", "\u103a\u1031")


def tidy(text: str) -> str:
    """One order for vowel signs that look the same either way (AI after AA, not before), and a plain hyphen."""
    return text.replace("\u1032\u102b", "\u102b\u1032").replace("\u1032\u102c", "\u102c\u1032").replace("\u2212", "-")


def burmese_nga(text: str) -> str:
    """NGA with asat and a tone mark is always Burmese: Mon spelling has no dot below or visarga after a final NGA.

    Fonts draw the Mon letter (U+105A) and the Burmese one (U+1004) the same there, so a reader cannot see the
    difference. Without a tone mark, language.burmese_letters decides from the word and its neighbours.
    """
    return re.sub("\u105a(?=\u1037\u103a|\u103a[\u1037\u1038])", "\u1004", text)


# Letters and the signs written on them: everything in the Myanmar block except digits, ၊ and ။
_LETTER = r"[\u1000-\u103f\u104c-\u108f\u109a-\u109f]"
_LATIN = r"[A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f]"
_TOUCHING = re.compile(rf"(?<={_LETTER})(?=\(|{_LATIN})|(?<=\))(?={_LETTER})|({_LATIN}[0-9]*)(?={_LETTER})")


def spacing(text: str) -> str:
    """One space between Mon or Burmese letters and a bracket or an English word that touches them.

    Digits and punctuation stay attached: ၁(က), (၁)။
    """
    return _TOUCHING.sub(lambda m: (m[1] or "") + " ", text)


def clean_text(text: str) -> str:
    """The rules above for a text of many lines, with one blank line between paragraphs."""
    return re.sub(r"\n{3,}", "\n\n", "\n".join(normalize(l) for l in tidy(text).splitlines())).strip()


# --------------------------------------------------------------------------- bold and italic
# In a document of `./mon app`, `<b>text</b>`, `<i>text</i>` and `<b><i>text</i></b>` are bold and italic text. The marks never
# contain each other in another way, a line break or a `|`. Anything else that looks like a tag is ordinary text.

_STYLED = re.compile(r"<b><i>([^\n|]+?)</i></b>|<b>([^\n|]+?)</b>|<i>([^\n|]+?)</i>")


def styled(text: str) -> list[tuple[bool, bool, str]]:
    """Pieces of a text: (bold, italic, letters)."""
    out, at = [], 0
    for m in _STYLED.finditer(text):
        out += [(False, False, text[at:m.start()]), (m.lastindex != 3, m.lastindex != 2, m[m.lastindex])]
        at = m.end()
    return [p for p in out + [(False, False, text[at:])] if p[2]]


def plain(text: str) -> str:
    """Without the marks for bold and italic."""
    return "".join(t for *_, t in styled(text))


def marked(letters: list[tuple[bool, bool, str]]) -> str:
    """The opposite of styled(). Spaces at the ends of a bold or italic piece stay outside. `markup` in web/app.js does the same."""
    out = []
    for (bold, italic), group in groupby(letters, key=lambda p: p[:2]):
        a, b = "<b>" * bold + "<i>" * italic, "</i>" * italic + "</b>" * bold
        wrap = lambda m: f"{m[1]}{a}{m[2]}{b}{m[3]}" if m[2] else m[0]
        out.append(re.sub(r"[^\n|]+", lambda m: re.sub(r"^(\s*)(.*?)(\s*)$", wrap, m[0], count=1), "".join(t for *_, t in group)))
    return "".join(out)


def replace_styled(text: str, what: str, by: str) -> str:
    """str.replace() that finds `what` also when a part of it is bold or italic. The new text looks like the first letter of the old."""
    letters = [(b, i, c) for b, i, t in styled(text) for c in t]
    whole, out, at = "".join(c for *_, c in letters), [], 0
    while (i := whole.find(what, at)) >= 0:
        out += [*letters[at:i], (*letters[i][:2], by)]
        at = i + len(what)
    return marked(out + letters[at:]) if at else text


# --------------------------------------------------------------------------- tables
# In a text, a table is a paragraph in which every line is one row: `| cell | cell |`. The model writes HTML.

def table_rows(paragraph: str) -> list[list[str]] | None:
    """The cells of a paragraph that is a table, row by row, or None. All rows get the same number of cells."""
    lines = [l.strip() for l in paragraph.split("\n") if l.strip()]
    if not lines or not all(len(l) > 2 and l[0] == l[-1] == "|" for l in lines):
        return None
    rows = [[c.strip() for c in l[1:-1].split("|")] for l in lines]
    wide = max(map(len, rows))
    return [r + [""] * (wide - len(r)) for r in rows]


def table_text(rows: list[list[str]]) -> str:
    cell = lambda t: " ".join(t.replace("|", "/").split())
    return "\n".join("| " + " | ".join(map(cell, r)) + " |" for r in rows)


def table_html(rows: list[list[str]]) -> str:
    """Label for the model. Like Surya's own tables it has no closing tags for cells and rows, which saves tokens."""
    return "<table>" + "".join("<tr>" + "".join(f"<td>{html.escape(c, quote=False)}" for c in r) for r in rows) + "</table>"


def html_tables(out: str) -> str:
    """The tables in the model's answer as paragraphs of `| cell | cell |` lines. The rest stays HTML."""
    def one(m):
        rows = [[re.sub(r"<[^>]+>", " ", c) for c in re.split(r"<t[dh][^>]*>", r)[1:]] for r in re.split(r"<tr[^>]*>", m[1])]
        rows = [r for r in rows if any(c.strip() for c in r)]
        return f"</p>{table_text(rows)}</p>" if rows else ""
    return re.sub(r"<table[^>]*>(.*?)(?:</table>|$)", one, out, flags=re.S)


_WA, _ZERO = "ဝ", "၀"
_DIGITS_1_9 = set("၁၂၃၄၅၆၇၈၉")
_MARKS = re.compile(r"[ါ-ှၖ-ၙၞ-ၠၢ-ၤၧ-ၭၱ-ၴႂ-ႍႏႚ-ႝ]")


def _is_myanmar_letter_or_mark(c: str) -> bool:
    cp = ord(c)
    return 0x1000 <= cp <= 0x109F and not (0x1040 <= cp <= 0x1049 or 0x1090 <= cp <= 0x1099)


def fix_wa_zero(text: str) -> str:
    """The letter WA (U+101D) and the digit ZERO (U+1040) look the same: decide from the neighbours.

    * followed by a vowel sign / medial / asat    -> WA (a letter carries marks, a digit never does)
    * next to a digit 1-9 (through other WA/ZERO) -> ZERO
    * next to a Myanmar letter or mark            -> WA
    * otherwise (alone in brackets, ...)          -> unchanged

    tests/test_text.py has an example of each change.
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
