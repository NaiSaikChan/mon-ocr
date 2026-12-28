"""`./mon render <stage>`: draw Mon text as images, with the label Surya's block OCR writes for them.

    prompt: "OCR this block image to HTML."
    target: "<p>...</p>"
"""

from __future__ import annotations

import io
import json
import os
import random
import shutil
import sys
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from .config import CORPUS, FONTS_JSON, IMAGES, ROOT, rel
from .shaping import require_shaping
from .text import BLOCK_PROMPT, normalize, syllables, to_block_target

G: dict = {}  # per-worker state: corpus lines, fonts, args


# --------------------------------------------------------------------------- text

def cut_syllables(text: str, max_chars: int) -> str:
    out = ""
    for s in syllables(text):
        if len(out) + len(s) > max_chars and out:
            break
        out += s
    return out.strip()


# Every Mon consonant, also those the text rarely has. U+1008 (JHA) is left out: Mon writes U+105B.
CONSONANTS = [chr(c) for c in (*range(0x1000, 0x1022), *range(0x105A, 0x105E)) if c != 0x1008]


# Letters that differ by a small stroke or loop: mixed up most often when they are bold or worn.
LOOKALIKES = "\u1005\u105c\u1001\u1005\u105c\u1012\u1013\u1017\u1015\u101d\u105a\u1004"
SUBSCRIPTS = "\u105a\u105c\u1005\u1007\u1002\u100d\u1015\u100a\u1012\u1010\u1017\u1019\u1000\u101c"


def is_consonant(c: str) -> bool:
    return c in CONSONANTS


def random_syllable_text(rng: random.Random, n: int) -> str:
    """Syllables of the text in random order, so there is nothing to memorize.

    The text is small, so a third of them get another first consonant (TA -> KA): that covers
    letter + vowel + final combinations the text itself does not contain.
    """
    out = []
    for _ in range(n):
        if rng.random() < 0.04:  # a number, set apart by spaces
            out.append(f" {rng.choice('၁၂၃၄၅၆၇၈၉')}{''.join(rng.choices('၀၁၂၃၄၅၆၇၈၉', k=rng.randint(0, 4)))} ")
            continue
        syl = rng.choice(G["syllables"])
        if is_consonant(syl[0]) and rng.random() < 0.33:
            syl = rng.choice(LOOKALIKES if rng.random() < 0.4 else CONSONANTS) + syl[1:]
        k = syl.find("\u1039")  # stacked letters: another lower one
        if 0 < k < len(syl) - 1 and rng.random() < 0.3:
            syl = syl[:k + 1] + rng.choice(SUBSCRIPTS) + syl[k + 2:]
        out.append(syl)
        if rng.random() < 0.3:
            out.append(" ")
    return "".join(out).strip()


def line_text(rng: random.Random, lines: list[str]) -> tuple[str, str]:
    """(source, text): word runs, syllable-cut spans, random syllables, or one word / syllable."""
    source = rng.choices(["words", "span", "random", "single"], G["mix"])[0]
    line = rng.choice(lines)
    if source == "single":
        word = rng.choice(line.split(" "))
        return source, word if rng.random() < 0.6 else rng.choice(syllables(word) or [word])
    if source == "random":
        return source, random_syllable_text(rng, rng.randint(2, 25))
    if source == "span":
        syl = syllables(line)
        n = rng.randint(2, 30)
        start = rng.randint(0, max(0, len(syl) - n))
        return source, "".join(syl[start:start + n]).strip()
    words = line.split(" ")
    n = rng.randint(2, 6) if rng.random() < 0.5 else rng.randint(6, 20)
    start = rng.randint(0, max(0, len(words) - n))
    text = " ".join(words[start:start + n])
    max_chars = rng.choice([40, 80, 120])
    return source, cut_syllables(text, max_chars) if len(text) > max_chars else text


def paragraph_text(rng: random.Random, lines: list[str]) -> tuple[str, str]:
    lo, hi = G["cfg"]["chars"]
    target = rng.randint(lo, hi)
    if rng.random() < G["random_share"]:
        return "random", cut_syllables(random_syllable_text(rng, target // 3), target)
    # Start at any word of any paragraph and run on into the next ones.
    i = rng.randrange(len(lines))
    words = lines[i].split(" ")
    text = " ".join(words[rng.randrange(len(words)):])
    while len(text) < target and i + 1 < len(lines):
        i += 1
        text += " " + lines[i]
    return "words", cut_syllables(text, target)


def wrap(text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    """Greedy wrap at spaces; a word wider than the line is broken at syllable boundaries."""
    lines, cur = [], ""
    for word in text.split(" "):
        cand = f"{cur} {word}" if cur else word
        if font.getlength(cand) <= width:
            cur = cand
            continue
        if cur:
            lines.append(cur)
            cur = ""
        if font.getlength(word) <= width:
            cur = word
            continue
        for s in syllables(word):
            if cur and font.getlength(cur + s) > width:
                lines.append(cur)
                cur = ""
            cur += s
    if cur:
        lines.append(cur)
    return lines


# --------------------------------------------------------------------------- render

@lru_cache(maxsize=512)
def load_font(path: str, index: int, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size=size, index=index, layout_engine=ImageFont.Layout.RAQM)


def pick_colors(rng: random.Random):
    if rng.random() < 0.05:  # light text on dark background
        bg = tuple(rng.randint(0, 60) for _ in range(3))
        fg = tuple(rng.randint(200, 255) for _ in range(3))
    else:
        base = rng.randint(215, 255)
        bg = tuple(min(255, base + rng.randint(-12, 6)) for _ in range(3))
        if rng.random() < 0.1:  # dark blue / red / brown ink
            fg = tuple(rng.randint(0, 120) for _ in range(3))
        else:
            v = rng.randint(0, 70)
            fg = (v, v, v)
    return bg, fg


def compose(mask: Image.Image, rng: random.Random, bg, fg) -> Image.Image:
    """Put the text mask on a (possibly textured) background."""
    w, h = mask.size
    base = np.empty((h, w, 3), np.float32)
    base[:] = bg
    if rng.random() < 0.3:  # low-frequency paper texture
        small = np.random.default_rng(rng.getrandbits(32)).normal(0, 1, (max(2, h // 16), max(2, w // 16)))
        tex = np.asarray(Image.fromarray(small.astype(np.float32)).resize((w, h), Image.BILINEAR))
        base += tex[..., None] * rng.uniform(2, 8)
    alpha = np.asarray(mask, np.float32)[..., None] / 255.0
    out = base * (1 - alpha) + np.array(fg, np.float32) * alpha
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


STYLES = ("smear", "stroke", "slant")


def pick_style(rng: random.Random, px: int) -> tuple[str, float]:
    """Artificial bold and italic, as word processors make them when a font has no such style.

    smear: printed twice, a little to the right, so only upright strokes get thicker and small loops close:
    bold CA (U+1005) then looks much like BBA (U+105C). stroke: every stroke gets thicker.
    """
    kind = rng.choices(STYLES, [0.55, 0.3, 0.15])[0]
    return kind, {"smear": px * rng.uniform(0.025, 0.07), "stroke": px * rng.uniform(0.012, 0.035),
                  "slant": rng.uniform(0.12, 0.3)}[kind]


def draw_text(canvas: Image.Image, xy: tuple[float, float], text: str, font, style=None, stroke: float = 0):
    """Draw on a one-channel mask, `xy` = left end of the baseline."""
    draw = ImageDraw.Draw(canvas)
    if style is None:
        draw.text(xy, text, font=font, fill=255, anchor="ls", stroke_width=stroke)
        return
    kind, k = style
    if kind == "stroke":
        draw.text(xy, text, font=font, fill=255, anchor="ls", stroke_width=k)
        return
    # The other two need a layer of their own.
    m = font.size
    w, h = int(font.getlength(text)) + 4 * m, 5 * m
    layer = Image.new("L", (w, h), 0)
    ImageDraw.Draw(layer).text((2 * m, 3 * m), text, font=font, fill=255, anchor="ls")
    if kind == "smear":
        out = layer
        for shift in np.arange(0.5, k + 0.25, 0.5):
            out = ImageChops.lighter(out, layer.transform((w, h), Image.AFFINE, (1, 0, -float(shift), 0, 1, 0), Image.BILINEAR))
        layer = out
    else:  # the baseline stays where it is
        layer = layer.transform((w, h), Image.AFFINE, (1, k, -k * 3 * m, 0, 1, 0), Image.BICUBIC)
    x, y = round(xy[0]) - 2 * m, round(xy[1]) - 3 * m
    old = canvas.crop((x, y, x + w, y + h))
    canvas.paste(ImageChops.lighter(old, layer), (x, y))


def styled_runs(rng: random.Random, text: str, px: int) -> list[tuple[str, tuple | None]]:
    """The text cut into pieces with their style: one stretch of syllables, or everything, is bold or italic."""
    style = pick_style(rng, px)
    syl = syllables(text)
    if len(syl) < 3 or rng.random() < 0.4:
        return [(text, style)]
    a = rng.randrange(len(syl) - 1)
    b = rng.randint(a + 1, min(len(syl), a + 12))
    return [r for r in (("".join(syl[:a]), None), ("".join(syl[a:b]), style), ("".join(syl[b:]), None)) if r[0]]


def render(text_lines: list[str], font, rng: random.Random, align: str, indent: int, styled: float = 0):
    """`styled`: how often a line gets artificial bold or italic letters."""
    ascent, descent = font.getmetrics()
    line_h = int((ascent + descent) * rng.uniform(0.9, 1.3))
    widths = [font.getlength(t) for t in text_lines]
    max_w = int(max(widths))
    margin = ascent + descent
    canvas = Image.new("L", (max_w + indent + 2 * margin, line_h * len(text_lines) + 2 * margin), 0)
    for k, (t, w) in enumerate(zip(text_lines, widths)):
        if align == "center":
            x = margin + (max_w - w) / 2
        elif align == "right":
            x = margin + max_w - w
        else:
            x = margin + (indent if k == 0 else 0)
        runs = styled_runs(rng, t, font.size) if styled and rng.random() < styled else [(t, None)]
        for part, style in runs:
            draw_text(canvas, (x, margin + k * line_h + ascent), part, font, style)
            x += font.getlength(part)
    bbox = canvas.getbbox()
    if bbox is None:
        return None
    # Crop to the ink with random padding, like a layout block crop.
    pad = [rng.randint(2, max(3, line_h // 2)) for _ in range(4)]
    x0, y0, x1, y1 = bbox
    return canvas.crop((max(0, x0 - pad[0]), max(0, y0 - pad[1]),
                        min(canvas.width, x1 + pad[2]), min(canvas.height, y1 + pad[3])))


def augment(img: Image.Image, rng: random.Random, font_px: int, bg) -> tuple[Image.Image, list[str]]:
    done = []
    if rng.random() < 0.3:  # condensed / wide lettering, as in titles
        f = rng.uniform(0.7, 1.25)
        img = img.resize((max(8, int(img.width * f)), img.height), Image.BICUBIC)
        done.append(f"stretch{f:.2f}")
    if rng.random() < 0.25:  # photocopy / fax: black and white with rough edges and specks
        arr = np.asarray(img.convert("L"), np.float32)
        if arr.mean() > 128:
            g = np.random.default_rng(rng.getrandbits(32))
            lo, hi = np.percentile(arr, 1), np.percentile(arr, 90)
            soft = np.asarray(Image.fromarray(np.clip(arr + g.normal(0, 14, arr.shape), 0, 255).astype(np.uint8))
                              .filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 0.9))), np.float32)
            out = np.where(soft < lo + (hi - lo) * rng.uniform(0.4, 0.68), 0, 255).astype(np.uint8)
            for _ in range(rng.randint(0, 12)):
                y, x = rng.randrange(out.shape[0]), rng.randrange(out.shape[1])
                r = rng.randint(1, max(1, font_px // 22))
                out[y:y + r, x:x + r] = 0
            img = Image.fromarray(out).filter(ImageFilter.GaussianBlur(rng.uniform(0, 0.7))).convert("RGB")
            bg = (255, 255, 255)
            done.append("scan")
    elif rng.random() < 0.15:  # faded ink
        arr = np.asarray(img, np.float32)
        k = rng.uniform(0.25, 0.55)
        img = Image.fromarray((np.array(bg, np.float32) * (1 - k) + arr * k).astype(np.uint8))
        done.append(f"faded{k:.2f}")
    if rng.random() < 0.3:
        a = rng.uniform(-1.5, 1.5)
        img = img.rotate(a, resample=Image.BICUBIC, expand=True, fillcolor=bg)
        done.append(f"rotate{a:.1f}")
    if rng.random() < 0.15 and font_px >= 28:
        # Thinning takes 2 px off a stroke: only large letters stay readable.
        thin = font_px >= 48 and rng.random() < 0.5
        img = img.filter(ImageFilter.MaxFilter(3) if thin else ImageFilter.MinFilter(3))
        done.append("thin" if thin else "bold")
    if rng.random() < 0.3:
        f = rng.uniform(0.4, 0.8)
        w, h = img.size
        img = img.resize((max(1, int(w * f)), max(1, int(h * f))), Image.BILINEAR).resize((w, h), Image.BILINEAR)
        done.append(f"lowres{f:.2f}")
    if rng.random() < 0.3:
        r = rng.uniform(0.3, 1.2)
        img = img.filter(ImageFilter.GaussianBlur(r))
        done.append(f"blur{r:.1f}")
    if rng.random() < 0.3:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.6, 1.3))
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.85, 1.1))
        done.append("contrast")
    if rng.random() < 0.3:
        arr = np.asarray(img, np.float32)
        arr += np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(3, 12), arr.shape)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        done.append("noise")
    if rng.random() < 0.2:
        img = img.convert("L").convert("RGB")
        done.append("gray")
    if rng.random() < 0.3:
        q = rng.randint(30, 85)
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=q)
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        done.append(f"jpeg{q}")
    return img, done


# --------------------------------------------------------------------------- worker

def init_worker(stage: str, split: str, cfg: dict, lines: list[str], train_lines: list[str], fonts: list[dict]):
    # Unique syllables, so a rare one is drawn as often as a common one. Digits are left out:
    # a zero dropped between letters would be wrong (numbers still come from the real text).
    inv = sorted({s for line in train_lines for w in line.split(" ") for s in syllables(w)
                  if not all("\u1040" <= c <= "\u1049" or c.isdigit() for c in s)})
    held_out = split != "train"  # val/test: only real text the model has not seen
    mix = cfg.get("mix", [1, 0, 0, 0])
    G.update(stage=stage, split=split, cfg=cfg, lines=lines, fonts=fonts, syllables=inv,
             mix=[mix[0], mix[1], 0, mix[3]] if held_out else mix,
             random_share=0 if held_out else cfg.get("random_share", 0))


# Families that books and documents are set in. The others are mostly for titles.
TEXT_FAMILIES = {"Padauk", "Pyidaungsu", "MON3 Anonta 1", "Noto Sans Myanmar", "Noto Serif Myanmar"}


def pick_family(rng: random.Random, fonts: list[dict]) -> str:
    """Families are equally likely, but at least half of the images use a text font."""
    names = sorted({f["family"] for f in fonts})
    common = [n for n in names if n in TEXT_FAMILIES]
    return rng.choice(common if common and rng.random() < 0.4 else names)


def pick_font(rng: random.Random, text: str) -> dict | None:
    """A font that has every character. Padauk has two files, but counts once."""
    need = {ord(c) for c in text if not c.isspace()}
    usable = [f for f in G["fonts"] if need <= f["cmap"]]
    if not usable:
        return None
    family = pick_family(rng, usable)
    return rng.choice([f for f in usable if f["family"] == family])


def pick_px(rng: random.Random) -> int:
    lo, hi = G["cfg"]["font_px"]
    if G["stage"] == "line" and rng.random() < 0.7:  # most scans: 28-56 px at 192 DPI
        lo, hi = max(lo, 28), min(hi, 56)
    return rng.randint(lo, hi)


def make_sample(i: int):
    stage, split = G["stage"], G["split"]
    rng = random.Random(f"{stage}/{split}/{i}")
    for _ in range(20):
        source, text = (line_text if stage == "line" else paragraph_text)(rng, G["lines"])
        # Cutting and joining makes new neighbours (WA/ZERO, JA + medial YA): normalize the final text again.
        text = normalize(text)
        spec = pick_font(rng, text) if text else None
        if spec:
            break
    else:
        return None
    px = pick_px(rng)
    font = load_font(spec["path"], 0, px)

    text_lines, align, indent = [text], "left", 0
    if stage == "paragraph":
        text_lines = wrap(text, font, rng.randint(*G["cfg"]["width_em"]) * px)
        align = rng.choices(["left", "center", "right"], [0.85, 0.1, 0.05])[0]
        indent = px * rng.randint(1, 3) if align == "left" and rng.random() < 0.3 else 0

    mask = render(text_lines, font, rng, align, indent, G["cfg"].get("styled", 0))
    if mask is None:
        return None
    bg, fg = pick_colors(rng)
    img = compose(mask, rng, bg, fg)
    augs = []
    if rng.random() >= 0.25:
        img, augs = augment(img, rng, px, bg)

    path = Path(split) / f"{i // 1000:03d}" / f"{i:06d}.png"
    dst = IMAGES / stage / path
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst, compress_level=3)
    return {"id": f"{split}-{i:06d}", "image": str(path), "prompt": BLOCK_PROMPT, "target": to_block_target(text),
            "text": text, "source": source, "font": spec["family"], "px": px, "n_lines": len(text_lines),
            "size": list(img.size), "aug": augs}


# --------------------------------------------------------------------------- preview

def contact_sheet(stage: str, n: int, width: int = 1400) -> Path:
    """Images with their labels (green) underneath, for a Mon reader to check."""
    folder = IMAGES / stage
    recs = [json.loads(l) for l in (folder / "train.jsonl").open(encoding="utf-8")]
    recs = random.Random(0).sample(recs, min(n, len(recs)))
    font_path = next(f["path"] for f in json.loads(FONTS_JSON.read_text()) if f["ok"])
    label, small = load_font(str(ROOT / font_path), 0, 22), load_font(str(ROOT / font_path), 0, 14)
    tiles = []
    for r in recs:
        img = Image.open(folder / r["image"]).convert("RGB")
        k = min(1.0, (width - 20) / img.width)
        img = img.resize((max(1, int(img.width * k)), max(1, int(img.height * k))))
        rows = wrap(r["text"], label, width - 20)
        tile = Image.new("RGB", (width, img.height + 40 * len(rows) + 40), "white")
        tile.paste(img, (10, 5))
        d = ImageDraw.Draw(tile)
        for j, row in enumerate(rows):
            d.text((10, img.height + 10 + 40 * j), row, font=label, fill=(0, 100, 0))
        d.text((10, tile.height - 26), f"{r['id']}  {r['font']} {r['px']}px  {r['source']}  {' '.join(r['aug'])}",
               font=small, fill=(120, 120, 120))
        d.line([(0, tile.height - 1), (width, tile.height - 1)], fill=(190, 190, 190))
        tiles.append(tile)
    sheet = Image.new("RGB", (width, sum(t.height for t in tiles)), "white")
    y = 0
    for t in tiles:
        sheet.paste(t, (0, y))
        y += t.height
    out = folder / "preview.png"
    sheet.save(out)
    return out


# --------------------------------------------------------------------------- main

def letters_of(path: str) -> set[int]:
    """The characters a font can really draw. Some fonts list a sign, such as the full stop, and draw nothing for it:
    the label would then name something that is not in the picture."""
    font, listed = ImageFont.truetype(path, 40), set(TTFont(path, lazy=True).getBestCmap())
    signs = [c for c in listed if 0x21 <= c <= 0x7E or 0x2010 <= c <= 0x2027 or 0x2030 <= c <= 0x205E]
    return listed - {c for c in signs if not font.getmask(chr(c)).getbbox()}


def main(cfg: dict, stage: str):
    require_shaping()
    if not FONTS_JSON.exists():
        sys.exit("Run ./mon text first")
    rc = cfg[stage]["render"]
    read = lambda s: (CORPUS / f"{s}.txt").read_text(encoding="utf-8").splitlines()
    fonts = []
    for f in json.loads(FONTS_JSON.read_text(encoding="utf-8")):
        if f["ok"]:
            path = str(ROOT / f["path"])
            fonts.append({"path": path, "family": f["family"], "cmap": letters_of(path)})
    out = IMAGES / stage
    out.mkdir(parents=True, exist_ok=True)
    ctx = get_context("spawn")
    for split in ("train", "val", "test"):
        shutil.rmtree(out / split, ignore_errors=True)  # images of an earlier render of this stage
        part = out / f"{split}.jsonl.part"
        written = 0
        with part.open("w", encoding="utf-8") as fh, \
                ctx.Pool(min(8, max(1, (os.cpu_count() or 2) - 1)), init_worker,
                         (stage, split, rc, read(split), read("train"), fonts)) as pool:
            for rec in pool.imap(make_sample, range(rc[split]), chunksize=16):
                if rec:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    written += 1
                    if written % 2000 == 0:
                        print(f"  {split} {written}/{rc[split]}", flush=True)
        part.replace(out / f"{split}.jsonl")
        print(f"{stage} {split}: {written} images")
    sheet = contact_sheet(stage, 24 if stage == "line" else 8)
    print(f"✅ Images are ready. A Mon reader should check this sheet (text in the image = green text): {rel(sheet)}")
