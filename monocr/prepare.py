"""`./mon text`: clean and split the text, then check the tokenizer and the fonts against it."""

from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

import uharfbuzz as hb
from fontTools.ttLib import TTFont
from PIL import ImageFont

from .config import CORPUS, FONTS_JSON, INPUT, REPORTS, rel, write_json
from .text import (MON_SPECIFIC, MYANMAR_BLOCK, char_name, has_mon_specific, myanmar_ratio, normalize,
                   syllables, to_block_target)

SPLITS = ("train", "val", "test")


# --------------------------------------------------------------------------- text

def split_of(line: str, val: float, test: float) -> str:
    # Decided by a hash of the text: a paragraph stays in its split when more text is added later.
    h = int(hashlib.md5(line.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test else "val" if h < test + val else "train"


def clean_corpus(cfg: dict) -> dict[str, list[str]]:
    files = sorted((INPUT / "text").rglob("*.txt"))
    if not files:
        sys.exit("No .txt file in input/text/ (see README: Add your data)")
    stats, seen, out = Counter(), set(), {s: [] for s in SPLITS}
    for f in files:
        for raw in f.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            if not raw.strip():
                continue
            line = normalize(raw)
            if "\ufffd" in line:
                stats["dropped: broken UTF-8"] += 1
            elif not cfg["min_chars"] <= len(line) <= cfg["max_chars"]:
                stats["dropped: length"] += 1
            elif myanmar_ratio(line) < 0.5:
                stats["dropped: not Myanmar script"] += 1
            elif line in seen:
                stats["dropped: duplicate"] += 1
            else:
                seen.add(line)
                out[split_of(line, cfg["val"], cfg["test"])].append(line)
    CORPUS.mkdir(parents=True, exist_ok=True)
    for s, lines in out.items():
        (CORPUS / f"{s}.txt").write_text("".join(l + "\n" for l in lines), encoding="utf-8")

    everything = [l for ls in out.values() for l in ls]
    n = len(everything)
    print(f"text: {len(files)} file, {n} paragraphs, {sum(map(len, everything))} characters")
    print("  " + "  ".join(f"{s} {len(ls)}" for s, ls in out.items()))
    for k, v in stats.items():
        print(f"  {k}: {v}")
    if not all(out.values()):
        sys.exit("train, val or test is empty: add more text or change [text] in config.toml")
    if sum(map(has_mon_specific, everything)) < 0.2 * n:
        print("  ⚠️  Few lines have Mon-only letters: check that the text really is Mon")

    train_syl = {s for l in out["train"] for w in l.split() for s in syllables(w)}
    held_syl = [s for k in ("val", "test") for l in out[k] for w in l.split() for s in syllables(w)]
    new = Counter(s for s in held_syl if s not in train_syl)
    print(f"  unique syllables in train: {len(train_syl)}; "
          f"{sum(new.values()) / max(len(held_syl), 1):.1%} of val/test syllables never occur in train")
    unseen_chars = sorted({c for k in ("val", "test") for l in out[k] for c in l} - set("".join(out["train"])))
    if unseen_chars:
        print("  characters only in val/test:", " ".join(unseen_chars))
    return out


# --------------------------------------------------------------------------- tokenizer

def check_tokenizer(tok, lines: list[str]) -> list[str]:
    """Characters of the text the model has no token for (it could never write them)."""
    unk = tok.convert_tokens_to_ids("<unk>")
    known = lambda c: (ids := tok(c, add_special_tokens=False).input_ids) and unk not in ids
    chars = Counter("".join(lines))
    missing = [c for c in chars if not c.isspace() and not known(c)]
    mon_ok = [c for c in MON_SPECIFIC if known(c)]
    bad = sum(tok.decode(tok(to_block_target(l), add_special_tokens=False).input_ids) != to_block_target(l)
              for l in lines)
    print(f"tokenizer: {len(chars)} different characters, {len(missing)} unknown; "
          f"Mon letters {len(mon_ok)}/{len(MON_SPECIFIC)} known; labels that do not survive a round trip: {bad}")
    for c in missing:
        print(f"  unknown {c!r} U+{ord(c):04X} {char_name(c)} x{chars[c]}")
    return missing


# --------------------------------------------------------------------------- fonts

def check_fonts(lines: list[str]) -> list[dict]:
    """Missing glyphs, dotted circles (marks the font cannot attach) and Pillow-vs-HarfBuzz layout."""
    files = sorted(p for p in (INPUT / "fonts").rglob("*") if p.suffix.lower() in (".ttf", ".otf"))
    if not files:
        sys.exit("No font in input/fonts/")
    lines = random.Random(0).sample(lines, min(len(lines), 1500))
    lines = ["".join(c if ord(c) in MYANMAR_BLOCK else " " for c in l) for l in lines]
    fonts = []
    print("fonts:")
    for path in files:
        tt = TTFont(str(path), lazy=True)
        names = tt["name"]
        name = names.getDebugName(4) or path.stem
        family = names.getDebugName(16) or names.getDebugName(1) or name
        font = hb.Font(hb.Face(hb.Blob.from_file_path(str(path))))
        upem = font.face.upem
        pil = ImageFont.truetype(str(path), 64, layout_engine=ImageFont.Layout.RAQM)
        circle = font.get_nominal_glyph(0x25CC)
        tofu = dotted = layout = 0
        for line in lines:
            buf = hb.Buffer()
            buf.add_str(line)
            buf.guess_segment_properties()
            hb.shape(font, buf, {})
            gids = [g.codepoint for g in buf.glyph_infos]
            tofu += 0 in gids
            dotted += circle is not None and circle in gids
            want = sum(p.x_advance for p in buf.glyph_positions) * 64 / upem
            layout += abs(pil.getlength(line) - want) > 0.03 * want + 2
        ok = tofu <= 0.005 * len(lines) and dotted <= 0.02 * len(lines) and not layout
        fonts.append({"path": rel(path), "name": name, "family": family, "ok": ok})
        print(f"  {'✅' if ok else '❌'} {name:<18} missing glyph {tofu}  dotted circle {dotted}  wrong layout {layout}"
              f"  (of {len(lines)} lines)")
    write_json(FONTS_JSON, fonts)
    if not any(f["ok"] for f in fonts):
        sys.exit("No usable font")
    return fonts


def main(cfg: dict):
    from .model import load_processor
    from .shaping import require_shaping

    require_shaping()
    corpus = clean_corpus(cfg["text"])
    lines = [l for ls in corpus.values() for l in ls]
    missing = check_tokenizer(load_processor(cfg).tokenizer, lines)
    check_fonts(lines)
    REPORTS.mkdir(parents=True, exist_ok=True)
    if missing:
        sys.exit("⚠️  The model does not know some characters (see above): remove or fix them in the text and run again")
    print("✅ Text is ready")
