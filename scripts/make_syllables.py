"""Make monocr/syllables.json, which tells Mon words from Burmese ones (see monocr/language.py).

    uv run --no-project --python .venv/bin/python --with pyarrow scripts/make_syllables.py

It counts the syllables of the Mon and the Burmese Wikipedia (CC BY-SA) and of input/text/MonText4OCR.txt. Only the
numbers are kept, no text.
"""

import json
import math
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from monocr.language import WORD, to_burmese  # noqa: E402
from monocr.text import has_mon_specific, myanmar_ratio, syllables, tidy  # noqa: E402

LEAST = 15  # times that a syllable must be found


def lines(files: list[str], lang: str) -> list[str]:
    name = sorted(f for f in files if f.startswith(f"20231101.{lang}/"))[0]
    path = hf_hub_download("wikimedia/wikipedia", name, repo_type="dataset")
    texts = pq.read_table(path, columns=["text"]).column("text").to_pylist()
    return [line for t in texts for line in t.splitlines() if len(line) >= 20 and myanmar_ratio(line) > 0.9]


def count(texts: list[str]) -> Counter:
    out = Counter()
    for t in texts:
        for word in WORD.findall(tidy(t)):
            out.update(syllables(to_burmese(word)))
    return out


def main():
    files = list_repo_files("wikimedia/wikipedia", repo_type="dataset")
    own = (ROOT / "input" / "text" / "MonText4OCR.txt").read_text(encoding="utf-8-sig").splitlines()
    mon = count(lines(files, "mnw") + own)
    burmese = count([t for t in lines(files, "my") if not has_mon_specific(t)])
    found = [s for s in set(mon) | set(burmese) if mon[s] + burmese[s] >= LEAST]
    m, b = sum(mon.values()) + len(found) / 2, sum(burmese.values()) + len(found) / 2
    scores = {s: round(max(-6, min(6, math.log((mon[s] + 0.5) / m) - math.log((burmese[s] + 0.5) / b))), 1) for s in found}
    kept = {s: v for s, v in sorted(scores.items()) if abs(v) >= 0.5}
    out = ROOT / "monocr" / "syllables.json"
    out.write_text(json.dumps(kept, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{out.relative_to(ROOT)}: {len(kept)} syllables, {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
