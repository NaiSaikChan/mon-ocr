"""Is a word Mon or Burmese? Needed because fonts draw some letters of the two languages the same or nearly so.

The model was trained mostly on Mon, so it writes Burmese words with Mon letters: သၚ် for သင်, လီု for လို, ပြဳ for ပြီ.
`burmese_letters` puts the Burmese letters back, but only in words that are clearly Burmese. Mon words never change.

The decision comes from syllables.json: for each syllable, how much more often it is found in Mon than in Burmese text
(natural logarithm). scripts/make_syllables.py makes this file from the two Wikipedias.
"""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path

WORD = re.compile("[\u1000-\u103f\u104c-\u108f]+")
# Letters and stacks that Burmese does not have. MON NGA and MON II are left out: they are what is to be decided.
MON_ONLY = re.compile("[\u1028\u1034\u1035\u105b-\u1060]|\u1039[\u105a\u1002\u100d\u1017\u1007]")
CANDIDATE = re.compile("[\u105a\u1033]|\u102e\u102f")
LETTERS = str.maketrans({"\u105a": "\u1004", "\u1033": "\u102e"})
SURE = 5.0  # how much the evidence must favour Burmese before a word is changed
CHANGE = 4.0  # cost of changing the language from one word to the next


def to_burmese(word: str) -> str:
    return word.replace("\u102e\u102f", "\u102d\u102f").translate(LETTERS)


@cache
def table() -> dict[str, float]:
    from .text import ordered
    out: dict[str, float] = {}  # many people type the asat too early, so the file has some syllables twice
    for syllable, value in json.loads(Path(__file__).with_name("syllables.json").read_text(encoding="utf-8")).items():
        out[ordered(syllable)] = max(out.get(ordered(syllable), 0.0), value, key=abs)
    return out


def evidence(word: str) -> float:
    """Above 0: Mon, below 0: Burmese. The letters that the model mixes up count as equal."""
    from .text import syllables
    return sum(table().get(s, 0.0) for s in syllables(to_burmese(word)))


def between(gap: str) -> float:
    """How much a word says about the next one. A dictionary changes the language at = and at brackets."""
    return 0.0 if re.search(r"[=(/)]", gap) else CHANGE if not gap.strip() else CHANGE / 2


def judge(line: str) -> list[tuple[re.Match, float]]:
    """Each word of a line with its evidence, its neighbours included."""
    words = list(WORD.finditer(line))
    own = [evidence(w[0]) for w in words]
    costs = [between(line[a.end():b.start()]) for a, b in zip(words, words[1:])]

    def before(own: list[float], costs: list[float]) -> list[float]:
        """Evidence that reaches each word from the words before it, at most the cost of a change."""
        out, sum_ = [], 0.0
        for i, e in enumerate(own):
            if i:
                sum_ = max(-costs[i - 1], min(costs[i - 1], sum_))
            out.append(sum_)
            sum_ += e
        return out

    left, right = before(own, costs), before(own[::-1], costs[::-1])[::-1]
    return [(w, a + e + b) for w, a, e, b in zip(words, left, own, right)]


def burmese_letters(line: str) -> str:
    """Mon NGA, MON II and II + U in clearly Burmese words -> the Burmese letters."""
    if not CANDIDATE.search(line):
        return line
    out, end = [], 0
    for word, score in judge(line):
        sure = score <= -SURE and not MON_ONLY.search(word[0])
        out += [line[end:word.start()], to_burmese(word[0]) if sure else word[0]]
        end = word.end()
    return "".join(out) + line[end:]
