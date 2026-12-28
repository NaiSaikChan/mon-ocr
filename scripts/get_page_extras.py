"""Download what whole-page training needs besides Mon text. Run it before `./mon text`.

    uv pip install --python .venv/bin/python pyarrow
    .venv/bin/python scripts/get_page_extras.py

- work/corpus/en.txt and my.txt: Simple English and Burmese Wikipedia, for pages that mix languages.
  The text is by Wikipedia's authors, under CC BY-SA.
- input/latin/: fonts for the English words. Those in italic/ are only for short marks such as n. and v.
- input/fonts/: Noto Sans Myanmar and Noto Serif Myanmar.
All these fonts are under the SIL Open Font License 1.1, from https://github.com/google/fonts.
"""

import random
import sys
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from monocr.config import CORPUS, INPUT  # noqa: E402
from monocr.text import has_mon_specific, myanmar_ratio, normalize  # noqa: E402

FONTS = {
    "latin/Tinos-Regular.ttf": "tinos/Tinos-Regular.ttf",
    "latin/Tinos-Bold.ttf": "tinos/Tinos-Bold.ttf",
    "latin/italic/Tinos-Italic.ttf": "tinos/Tinos-Italic.ttf",
    "latin/italic/Tinos-BoldItalic.ttf": "tinos/Tinos-BoldItalic.ttf",
    "latin/Arimo.ttf": "arimo/Arimo%5Bwght%5D.ttf",
    "fonts/NotoSansMyanmar.ttf": "notosansmyanmar/NotoSansMyanmar%5Bwdth,wght%5D.ttf",
    "fonts/NotoSerifMyanmar.ttf": "notoserifmyanmar/NotoSerifMyanmar-Regular.ttf",
    "fonts/NotoSerifMyanmar-Bold.ttf": "notoserifmyanmar/NotoSerifMyanmar-Bold.ttf",
}


def articles(files, lang, cap=20000):
    name = sorted(f for f in files if f.startswith(f"20231101.{lang}/"))[0]
    path = hf_hub_download("wikimedia/wikipedia", name, repo_type="dataset")
    texts = pq.read_table(path, columns=["text"]).column("text").to_pylist()
    random.Random(1).shuffle(texts)
    return [line for t in texts[:cap] for line in t.splitlines()]


def main():
    for dst, src in FONTS.items():
        path = INPUT / dst
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(f"https://raw.githubusercontent.com/google/fonts/main/ofl/{src}") as r:
                path.write_bytes(r.read())
        print(path.relative_to(ROOT))
    files = list_repo_files("wikimedia/wikipedia", repo_type="dataset")
    en = [" ".join(line.split()) for line in articles(files, "simple")]
    en = [t for t in en if 50 <= len(t) <= 600 and all(32 <= ord(c) < 127 or 0xC0 <= ord(c) < 0x17F for c in t)]
    my = [normalize(line) for line in articles(files, "my")]
    my = [t for t in my if 20 <= len(t) <= 800 and myanmar_ratio(t) > 0.95 and not has_mon_specific(t)]
    CORPUS.mkdir(parents=True, exist_ok=True)
    for name, lines in (("en", en[:60000]), ("my", my[:60000])):
        (CORPUS / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"work/corpus/{name}.txt: {len(lines[:60000])} lines")


if __name__ == "__main__":
    main()
