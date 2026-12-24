"""Download the Mon Wikipedia as training text: input/text/mon_wikipedia.txt

    uv run --no-project --python .venv/bin/python --with pyarrow scripts/get_wikipedia.py

The text is by Wikipedia's authors, under CC BY-SA. Short lines and lines with
little Mon are left out, and so are lines with letters in an impossible order (typing errors), which
fonts draw with a dotted circle. NGA (U+1004) is written as Mon NGA (U+105A), because most fonts draw both the
same, so that one shape has one label.
"""

import sys
from pathlib import Path

import pyarrow.parquet as pq
import uharfbuzz as hb
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from monocr.text import has_mon_specific, myanmar_ratio, normalize  # noqa: E402

FILE = "20231101.mnw/train-00000-of-00001.parquet"


def typing_error_finder():
    path = ROOT / "input" / "fonts" / "Padauk-Regular.ttf"
    font = hb.Font(hb.Face(hb.Blob.from_file_path(str(path))))
    circle = font.get_nominal_glyph(0x25CC)

    def has_error(line: str) -> bool:
        buf = hb.Buffer()
        buf.add_str("".join(c if 0x1000 <= ord(c) <= 0x109F else " " for c in line))
        buf.guess_segment_properties()
        hb.shape(font, buf, {})
        return any(g.codepoint == circle for g in buf.glyph_infos)

    return has_error


def main():
    has_error = typing_error_finder()
    rows = pq.read_table(hf_hub_download("wikimedia/wikipedia", FILE, repo_type="dataset")).to_pylist()
    lines = {}
    for page in rows:
        for raw in page["text"].splitlines():
            line = normalize(raw)
            if 20 <= len(line) <= 2000 and myanmar_ratio(line) > 0.95 and has_mon_specific(line):
                line = normalize(line.replace("င", "ၚ").replace("၊၊", "။"))
                if not has_error(line):
                    lines[line] = None
    out = ROOT / "input" / "text" / "mon_wikipedia.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(l + "\n" for l in lines), encoding="utf-8")
    print(f"{len(lines)} paragraphs, {sum(map(len, lines))} characters: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
