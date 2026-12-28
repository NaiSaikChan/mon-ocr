"""`./mon render page` and `./mon render final`: whole pages for training.

The pages have book, newspaper, magazine and grammar layouts, with the text in reading order.

One rendered page gives up to three kinds of training records:
  page   whole page            -> <p>..</p> per block, in reading order
  layout whole page            -> Surya's layout JSON
  block  a block cut from it   -> <p>..</p>
"""
from __future__ import annotations

import html, io, json, math, os, random, re, shutil, sys
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from .config import CORPUS, FONTS_JSON, IMAGES, INPUT, ROOT, rel
from .render import draw_text, letters_of, pick_family, pick_style, random_syllable_text, load_font, G
from .shaping import require_shaping
from .text import BLOCK_PROMPT, normalize, syllables, table_html, table_rows, table_text, tidy

LAYOUT_PROMPT = ("Output the layout of this image as JSON. Each entry is a dict with "
                 '"label", "bbox", and "count" fields. Bbox is x0 y0 x1 y1, normalized 0-1000.')
PAGE_PX = 2_000_000   # small pages are enlarged to about this many pixels before reading
MAX_UP = 2.6
MY = "၁၂၃၄၅၆၇၈၉၀"
to_my = lambda n: "".join("၀၁၂၃၄၅၆၇၈၉"[int(c)] for c in str(n))
LATIN = re.compile(r"[A-Za-z\u00c0-\u024f][A-Za-z\u00c0-\u024f0-9 .,;:'/&()\-]*[A-Za-z0-9.)]|[A-Za-z]")


def up_factor(w: int, h: int, pixels: int = PAGE_PX) -> float:
    return min(MAX_UP, max(1.0, math.sqrt(pixels / (w * h))))


def vary_size(records, share, low=1_100_000):
    """Show some pages with fewer pixels than PAGE_PX, so that a page can also be read small, which is faster."""
    out = []
    for r in records:
        rng = random.Random(f"size/{r['id']}")
        if r.get("task") == "page" and rng.random() < share:
            w, h = r["size"]
            pixels = rng.uniform(low, PAGE_PX)
            r = {**r, "up": round(min(MAX_UP, math.sqrt(pixels / (w * h))), 3)}
        out.append(r)
    return out


# ------------------------------------------------------------------ fonts and drawing

@lru_cache(maxsize=32)
def latin_cmap(path):
    return frozenset(letters_of(path))


class Face:
    """A Mon font with a Latin companion; runs of Latin letters are drawn with the companion."""
    def __init__(self, spec, latin, px, nga):
        self.f, self.l = load_font(spec["path"], 0, px), load_font(latin, 0, max(6, int(px * .92)))
        self.cmap, self.px, self.nga, self.lcmap = spec["cmap"], px, nga, latin_cmap(latin)
        a, d = self.f.getmetrics()
        self.asc, self.h = a, a + d

    def runs(self, t):
        out, pos = [], 0
        def rest(s):
            cur, lat = "", None
            for c in s:
                k = ord(c) not in self.cmap and not c.isspace()
                if lat is not None and k != lat:
                    out.append((lat, cur)); cur = ""
                lat = k; cur += c
            if cur: out.append((lat, cur))
        for m in LATIN.finditer(t):
            rest(t[pos:m.start()]); out.append((True, m[0])); pos = m.end()
        rest(t[pos:])
        return out

    def known(self, t):
        """Drop characters neither font can draw, so the label never names an empty box."""
        return clean("".join(c for c in t if c.isspace() or ord(c) in self.cmap or ord(c) in self.lcmap))

    def ink(self, s):
        return s.replace("ၚ", "င") if self.nga else s

    def width(self, t):
        return sum((self.l if lat else self.f).getlength(self.ink(s)) for lat, s in self.runs(t))

    def draw(self, d, x, y, t, fill, stroke=0, style=None):
        for lat, s in self.runs(t):
            f = self.l if lat else self.f
            s = self.ink(s)
            if style and not lat: draw_text(d._image, (x, y + self.asc), s, f, style)
            else: d.text((x, y + self.asc), s, font=f, fill=fill, anchor="ls", stroke_width=stroke, stroke_fill=fill)
            x += f.getlength(s)


def wrap(t, face, w, indent=0, brk=False):
    lines, cur, cw, avail = [], [], 0.0, w - indent
    sp = face.width(" ")
    for word in t.split(" "):
        ww = face.width(word)
        room = avail - cw - (sp if cur else 0)
        if (ww > avail and ww > w * .5) or (brk and ww > room > face.px * 2.5):   # break at syllables
            piece = ""
            for s in re.findall(r"[A-Za-z0-9]+|[^A-Za-z0-9]+", word):
                for y in (syllables(s) or [s]):
                    if piece and cw + (sp if cur else 0) + face.width(piece + y) > avail:
                        cur.append(piece); lines.append((cur, True)); cur, cw, avail, piece = [], 0.0, w, ""
                    piece += y
            cur.append(piece); cw += face.width(piece) + (sp if len(cur) > 1 else 0)
            continue
        if cur and cw + sp + ww > avail:
            lines.append((cur, True)); cur, cw, avail = [], 0.0, w
        cw += ww + (sp if cur else 0); cur.append(word)
    if cur: lines.append((cur, False))
    return lines


# ------------------------------------------------------------------ text

def clean(t):
    return normalize(t)


def words(rng, n, lines=None):
    w = rng.choice(lines or G["lines"]).split(" ")
    s = rng.randint(0, max(0, len(w) - n))
    return clean(" ".join(w[s:s + n]))


def english(rng, lo, hi):
    w = rng.choice(G["en"]).split(" "); n = rng.randint(lo, hi); s = rng.randint(0, max(0, len(w) - n))
    return " ".join(w[s:s + n]).strip(" ,;:(")


def burmese(rng, lo, hi):
    t = rng.choice(G["my"]); syl = syllables(t); n = rng.randint(lo, hi); s = rng.randint(0, max(0, len(syl) - n))
    return clean("".join(syl[s:s + n])).strip("၊။ ,")


def phrases(rng):
    """A few phrases for a page that says nearly the same again and again, as books of monastic rules do. On such pages
    the model loses its place and leaves out sentences, unless it was trained on them."""
    return [words(rng, rng.randint(2, 7)) for _ in range(rng.randint(3, 9))]


def repetitive(rng, target, pool):
    """Whole sentences come back with one phrase exchanged, separated by ။ or ။ ပ ။"""
    mark = rng.choice(["။", " ။ ပ ။", "၊", " ။ ပ ။"])
    frame, out = rng.choices(pool, k=rng.randint(2, 5)), ""
    while len(out) < target:
        now = [p for p in frame]
        for _ in range(rng.choice([0, 1, 1, 2])): now[rng.randrange(len(now))] = rng.choice(pool)
        if rng.random() < .25: now.append(rng.choice(pool))
        out += " ".join(now) + (mark if rng.random() < .85 else "၊") + " "
    return out.strip()


def paragraph(rng, target, style):
    if style.get("phrases"):
        t = repetitive(rng, target, style["phrases"])
    elif rng.random() < G["random_share"]:
        t = random_syllable_text(rng, max(2, target // 3))
        w = t.split(" ")
        for k in range(len(w)):
            if rng.random() < .06: w[k] += rng.choice("၊။")
        t = " ".join(w)
    else:
        i = rng.randrange(len(G["lines"])); w = G["lines"][i].split(" ")
        t = " ".join(w[rng.randrange(len(w)) if rng.random() < .5 else 0:])
        while len(t) < target and i + 1 < len(G["lines"]):
            i += 1; t += " " + G["lines"][i]
    if len(t) > target:
        cut = t.rfind(" ", int(target * .6), target)
        t = t[:cut if cut > 0 else target]
        if cut <= 0:
            t = "".join(syllables(t)[:-1]) or t
    w = t.split(" ")
    for _ in range(max(1, len(w) // 12)):
        r, k = rng.random(), rng.randrange(len(w))
        if r < style["en"]:
            e = english(rng, 1, 4)
            w[k] += rng.choice([f"({e})", f" {e} ", f" ({e}) ", f" {e} "])
        elif r < style["en"] + style["my"]:
            if style.get("dictionary") and rng.random() < .3:  # an entry that only points to another one
                word = rng.choice(w).strip("၊။()“”‘’= ") or "ဘာ"
                w[k] += f" ({rng.choice(['န', 'ကြိ', 'နဝိ', 'ကြိဝိ'])}) ‘{word}’ ရှု။"
                continue
            size = (5, 40) if style.get("dictionary") else (2, 8)
            w[k] += rng.choice(["({})", " ({}) ", " = “{}” "][:3 if style.get("dictionary") else 2]).format(burmese(rng, *size))
        elif r < style["en"] + style["my"] + .18:
            a, b = rng.choice([("“", "”"), ("‘", "’")]); j = min(len(w) - 1, k + rng.randint(0, 6))
            w[k] = a + w[k]; w[j] += b
        elif r < style["en"] + style["my"] + .26:
            w[k] = f"({w[k].strip('၊။()')})"
        elif r < style["en"] + style["my"] + .34:
            w[k] += f" ({to_my(rng.randint(1, 99))})" if rng.random() < .6 else f" {to_my(rng.randint(1900, 2030))}"
    t = clean(" ".join(w))
    if rng.random() < .6 and t[-1] not in "။”’)":
        t = t.rstrip("၊ ") + "။"
    return t


# ------------------------------------------------------------------ page builder

class Page:
    def __init__(self, rng, i):
        self.rng = rng
        self.px = rng.randint(24, 32)
        need = set(map(ord, "ကၚၛၜၝၞၟၠဳဴ၊။"))
        def pick():
            family = pick_family(rng, G["fonts"])
            return rng.choice([f for f in G["fonts"] if f["family"] == family])
        self.body, self.head = pick(), pick() if rng.random() < .6 else None
        self.head = self.head or self.body
        self.latin = rng.choice(G["latin"])
        self.nga = rng.random() < .35
        self.lead = rng.uniform(.82, 1.25)
        self.justify = rng.random() < .65
        self.brk = rng.random() < .6
        self.indent = self.px * rng.choice([0, 2, 2, 3, 4])
        self.gap = rng.uniform(.0, .9)
        self.blocks = []
        self.pics = []
        self.signs = []  # lettering inside a photo, which is not text of the page
        self.style = {"en": rng.choice([0, 0, .1, .3]), "my": rng.choice([0, 0, 0, .2])}
        share = G["cfg"].get("repeat_share", 0)
        if share and rng.random() < share: self.style = {"en": 0, "my": 0, "phrases": phrases(rng)}
        share = G["cfg"].get("dictionary_share", 0)  # Mon words explained in Burmese
        if share and rng.random() < share: self.style = {"en": .02, "my": .8, "dictionary": True}

    def face(self, k=1.0, head=False):
        return Face(self.head if head else self.body, self.latin, max(8, int(self.px * k)), self.nga)

    def canvas(self, w, h):
        self.W, self.H = w, h
        self.img = Image.new("L", (w, h), 0); self.d = ImageDraw.Draw(self.img)

    def add(self, label, text, box):
        x0, y0, x1, y1 = box
        self.blocks.append({"label": label, "text": text, "box": [x0, y0, x1, y1]})

    def lh(self, f):
        return int(f.h * self.lead)

    def para(self, x, y, w, bottom, target, label="Text", k=1.0, align=None, text=None, head=False, stroke=0, indent=None):
        """Draw one paragraph; returns the new y, or None when nothing fits."""
        f = self.face(k, head); lh = self.lh(f)
        room = int((bottom - y - f.h) // lh) + 1
        if room < 1: return None
        fixed = text is not None
        if not fixed:
            text = paragraph(self.rng, target, self.style)
        text = f.known(text)
        if not text: return y
        ind = (self.indent if indent is None else indent) if align is None else 0
        ls = wrap(text, f, w, ind, self.brk)
        if len(ls) > room:
            if fixed: return None
            ls = ls[:room]; ls[-1] = (ls[-1][0], self.rng.random() < .5)
        out = []
        # Headings and some paragraphs in artificial bold, or a few words of a paragraph, as in dictionaries.
        style, span = None, (0, 0)
        if not stroke and self.rng.random() < G["cfg"].get("styled", 0) * (2 if head else 1):
            style, total = pick_style(self.rng, f.px), sum(len(ws) for ws, _ in ls)
            a = self.rng.randrange(max(1, total))
            span = (0, total) if head or self.rng.random() < .25 else (a, a + self.rng.randint(1, 8))
        sp, xs, count = f.width(" "), [], 0
        for n, (ws, full) in enumerate(ls):
            ws = [q for q in ws if q]
            if not ws: continue
            wd = [f.width(q) for q in ws]; tot = sum(wd) + sp * (len(ws) - 1); g = sp
            left = x + (ind if n == 0 else 0); av = w - (ind if n == 0 else 0)
            if align == "center": left = x + (w - tot) / 2
            elif align == "right": left = x + w - tot
            elif self.justify and full and len(ws) > 1: g = sp + (av - tot) / (len(ws) - 1)
            xs.append(left); cx = left
            for q, qw in zip(ws, wd):
                f.draw(self.d, cx, y + n * lh, q, 255, stroke, style if span[0] <= count < span[1] else None)
                cx += qw + g; count += 1
            xs.append(cx - g); out.append((ws, full))
        if not out: return None
        # Re-join: a word broken at a syllable has no space in the text.
        joined = self.rejoin(text, out)
        end = y + (len(ls) - 1) * lh + f.h
        self.add(label, joined, (min(xs), y, max(xs), end))
        return end + int((lh - f.h) if lh > f.h else 0)

    @staticmethod
    def rejoin(text, ls):
        n = sum(len(q) for ws, _ in ls for q in ws)      # printed letters, no spaces
        out, k = "", 0
        for c in text:
            if c != " ":
                if k == n: break
                k += 1
            out += c
        return out.strip()

    def rows(self, x, y, w, bottom, cols, n, label="Text", border=False, k=1.0):
        """Aligned columns, read row by row (word lists, verse in two halves, tables)."""
        f = self.face(k); lh = int(self.lh(f) * (1.25 if border else 1)); r = self.rng
        kinds = cols
        num = r.random() < .5 and not border
        fr = [r.uniform(.7, 1.3) for _ in kinds]; s = sum(fr); nx = f.width("၁၀။  ") if num else 0
        cx = [x + nx]
        for q in fr[:-1]: cx.append(cx[-1] + (w - nx) * q / s)
        cw = [(w - nx) * q / s - f.px * .8 for q in fr]
        txt, right, y0, start = [], x, y, r.choice([1, 1, 1, r.randint(1, 30)])
        for j in range(n):
            if y + f.h > bottom: break
            cells = []
            for kind, c0, c1 in zip(kinds, cx, cw):
                for _ in range(6):
                    t = {"mon": lambda: words(r, r.randint(1, 3)), "en": lambda: english(r, 1, 4),
                         "ven": lambda: "(v) to " + english(r, 1, 3), "my": lambda: f"({burmese(r, 2, 6)})",
                         "eq": lambda: "= " + words(r, r.randint(1, 3)),
                         "syl": lambda: r.choice(G["syllables"])}[kind]()
                    t = f.known(t)
                    if len(t) > 2 * (kind in ("my", "eq")) and f.width(t) <= c1: break
                else: t = clean(r.choice(G["syllables"]))
                f.draw(self.d, c0, y, t, 255); right = max(right, c0 + f.width(t)); cells.append(t)
            if num:
                f.draw(self.d, x, y, to_my(start + j) + "။", 255); cells.insert(0, to_my(start + j) + "။")
            txt.append(table_text([cells]) if border else " ".join(cells)); y += lh
        if not txt: return None
        end = y - lh + f.h
        if border:
            for j in range(len(txt) + 1):
                yy = y0 - 4 + j * lh; self.d.line([(x - 8, yy), (x + w, yy)], fill=255, width=2)
            for c0 in cx + [x + w + 8]: self.d.line([(c0 - 8, y0 - 4), (c0 - 8, y0 - 4 + len(txt) * lh)], fill=255, width=2)
            end = y0 + len(txt) * lh; right = x + w
        self.add("Table" if border else label, "\n".join(txt), (x, y0, right, end))
        return end

    def verse(self, x, y, w, bottom):
        f = self.face(); lh = self.lh(f); r = self.rng; y0 = y; out = []; right = x
        x += r.choice([0, 1, 2, 3]) * f.px; al = r.random() < .3
        for j in range(r.randint(2, 6)):
            if y + f.h > bottom: break
            t = f.known(words(r, r.randint(2, 6))).strip("၊။ ")
            if not t: continue
            t += r.choice(["၊", "။", "။", ""])
            while f.width(t) > w * .9 and " " in t: t = t.rsplit(" ", 1)[0]
            if f.width(t) > w: continue
            f.draw(self.d, x + ((w - f.width(t)) / 2 if al else 0), y, t, 255); right = max(right, x + f.width(t)); out.append(t); y += lh
        if not out: return None
        self.add("Text", "\n".join(out), (x, y0, min(self.W, right), y - lh + f.h))
        return y

    def header(self, x, y, w):
        r = self.rng; f = self.face(r.uniform(.85, 1.05), head=r.random() < .4); st = int(r.random() < .3)
        num = to_my(r.randint(1, 400)); num = r.choice([num, num, f"({num})", f"( {num} )"])
        title = f.known(words(r, r.randint(1, 4))).strip("၊။ ")
        while f.width(title) > w * .55 and " " in title: title = title.rsplit(" ", 1)[0]
        if f.width(title) > w * .6 or not title: title = "မန်"
        parts = [title, num] if r.random() < .5 else [num, title]
        if r.random() < .2:
            t2 = f.known(words(r, 1)) or "မန်"
            if f.width(t2) < w * .15: parts = [t2] + [title, num]
        if len(parts) == 3: pos = [x, x + (w - f.width(parts[1])) / 2, x + w - f.width(parts[2])]
        elif parts[0] == num: pos = [x, x + (w - f.width(title)) / 2]
        else: pos = [x + (w - f.width(title)) / 2, x + w - f.width(num)]
        for p, t in zip(pos, parts): f.draw(self.d, p, y, t, 255, st)
        self.add("Page-Header", " ".join(parts), (pos[0], y, pos[-1] + f.width(parts[-1]), y + f.h))
        if r.random() < .15: self.d.line([(x, y + f.h + 4), (x + w, y + f.h + 4)], fill=255, width=2)
        return y + int(f.h * r.uniform(1.2, 2.2))

    def heading(self, x, y, w, bottom, k=None, align="center", n=None):
        r = self.rng; t = words(r, n or r.randint(1, 6)).strip("၊ ")
        if not t: return y
        if r.random() < .25: t = f"{to_my(r.randint(1, 40))}။ {t}"
        if self.style["en"] and r.random() < .15: t = english(r, 2, 6)
        q = self.para(x, y, w, bottom, 0, "Section-Header", k or r.uniform(1, 1.35), align, clean(t), True, int(r.random() < .5), 0)
        return y if q is None else q + int(self.px * r.uniform(.1, .7))

    def flow(self, x, y, w, bottom, dense=False, heads=.18):
        """Fill a column with paragraphs, headings, verses and lists."""
        r = self.rng
        while bottom - y > self.px * 1.6:
            q, p = None, r.random()
            if p < heads and bottom - y > self.px * 5: q = self.heading(x, y, w, bottom); 
            elif p < heads + .08 and not dense: q = self.verse(x, y, w, bottom)
            elif p < heads + .18 and not dense and w > 500:
                kinds = r.choice([["mon", "mon"], ["mon", "mon"], ["mon", "eq"], ["syl"] * r.randint(3, 6), ["mon", "mon", "mon"]]
                                 + ([["mon", "ven", "my"], ["mon", "en"], ["mon", "en", "my"]] * 2 if self.style["en"] else []))
                q = self.rows(x + r.choice([0, 0, 60]), y, w - 70, bottom, kinds, r.randint(2, 9), border=kinds[0] == "syl" or r.random() < .1)
            elif p < heads + .22 and not dense:
                q = self.para(x + self.px * 2, y, w - self.px * 2, bottom, r.randint(40, 300), indent=0)
            else: q = self.para(x, y, w, bottom, r.choice([r.randint(20, 120), r.randint(100, 420), r.randint(100, 420)]))
            if q is None: break
            if q > y: y = q + int(self.px * self.gap * r.uniform(.6, 1.4))
        return y

    def picture(self, box):
        self.pics.append(box); self.add("Image", None, box)

    def sign(self, box):
        """A banner with a few lines of lettering inside a photo. It gets no label."""
        r = self.rng; x0, y0, x1, y1 = box; w, h = x1 - x0, y1 - y0; f = self.face(r.uniform(.9, 1.6)); y = y0 + h * r.uniform(.05, .25)
        for _ in range(r.randint(1, 5)):
            t = f.known(words(r, r.randint(1, 4))).strip("၊။ ")
            if y + f.h > y1 - 4: break
            if t and f.width(t) < w * .8: self.signs.append((x0 + (w - f.width(t)) / 2, y, t, f, box))
            y += self.lh(f)

    def contents(self, x, y, w, bottom):
        """A list of contents: title, leader, page number. A leader of any length is written as five signs."""
        r = self.rng; f = self.face(); lh = int(self.lh(f) * r.uniform(1, 1.35)); mark = r.choice(["-", "-", ".", ".", "->"])
        mon = r.random() < .5; n = r.randint(1, 60); two = r.random() < .4; wide = 0; out = []; y0 = y
        def leader(m, a, b):
            if m == "->":
                q = f.px * r.uniform(.7, 1); c = y + f.h * .55; k = a + q * .2
                while k + q * .8 < b:
                    self.d.line([(k, c), (k + q * .75, c)], fill=255, width=2)
                    self.d.polygon([(k + q * .8, c), (k + q * .5, c - q * .2), (k + q * .5, c + q * .2)], fill=255); k += q
            else:
                step = f.width(m * 20) / 20
                f.draw(self.d, a, y, m * max(5, int((b - a) / step)), 255)
        def flush():
            nonlocal out, y0, wide
            if out: self.add("Table-Of-Contents", "\n".join(out), (x, y0, wide, y - lh + f.h))
            out, wide = [], 0
        while y + f.h < bottom:
            unit = r.random() < .12; pad = 0 if unit else f.px * 2; num = to_my(n) if mon else str(n)
            for lang in (["en", "mon"] if two else [r.choice(["mon", "mon", "en"])]):
                t = f.known(english(r, 1, 5) if lang == "en" else words(r, r.randint(1, 5))).strip("၊။ -.")
                end = x + w - f.width(num)
                while f.width(t) > (w - pad) * .7 and " " in t: t = t.rsplit(" ", 1)[0]
                if not t or f.width(t) > (w - pad) * .75 or y + f.h > bottom: continue
                m = "->" if unit and r.random() < .5 else mark; gap = r.choice(["", " "]); a = x + pad + f.width(t) + f.px * (.4 if gap else .1)
                if not out: y0 = y
                f.draw(self.d, x + pad, y, t, 255); leader(m, a, end - f.px * .15); f.draw(self.d, end, y, num, 255)
                out.append(f"{t}{gap}{m * 5}{num}"); wide = x + w; y += lh
            n += r.randint(0, 6)
        flush()
        return y

    def halves(self, x, y, w, bottom):
        """Verses whose lines are printed in two halves far apart: each line is read across."""
        r = self.rng; f = self.face(); lh = self.lh(f); a, b = x + w * r.uniform(0, .18), x + w * r.uniform(.5, .62)
        for _ in range(r.randint(1, 5)):
            out, y0, right = [], y, x
            for _ in range(r.choice([2, 4, 4, 4, 5, 6])):
                if y + f.h > bottom: break
                p, q = (f.known(words(r, r.randint(1, 4))).strip("၊။ ") for _ in range(2))
                while f.width(p) > (b - a) * .85 and " " in p: p = p.rsplit(" ", 1)[0]
                while f.width(q) > (x + w - b) and " " in q: q = q.rsplit(" ", 1)[0]
                if not p or not q or f.width(p) > (b - a) * .92 or f.width(q) > x + w - b: continue
                q += r.choice(["", "", "။"]) if f.width(q + "။") <= x + w - b else ""
                f.draw(self.d, a, y, p, 255); f.draw(self.d, b, y, q, 255)
                out.append(f"{p} {q}"); right = max(right, b + f.width(q)); y += lh
            if out: self.add("Text", "\n".join(out), (a, y0, right, y - lh + f.h))
            y += int(lh * r.uniform(.6, 1.2))
        return y

    def cries(self, x, y, w, bottom):
        """A cry or a sound printed a few times in a row, and then the text goes on: the model must stop in time."""
        r = self.rng; f = self.face(); lh = self.lh(f); a, b = (r.choice(G["syllables"]) for _ in range(2))
        dots = r.choice([" .. ", "... ", "၊ ", " ", " - "]); end = r.choice([" ...", "...", "။", ""]); one = r.choice([a + " ", ""]) + dots.join([b] * r.randint(2, 4)) + end
        for _ in range(r.randint(1, 3)):
            t = f.known(" ".join([one] * r.randint(1, 3))); n = r.randint(1, 4); y0 = y
            if f.width(t) > w * .95: t = f.known(one)
            if not t or f.width(t) > w * .95 or y + n * lh > bottom: break
            for _ in range(n): f.draw(self.d, x + f.px, y, t, 255); y += lh
            self.add("Text", "\n".join([t] * n), (x + f.px, y0, x + f.px + f.width(t), y - lh + f.h))
            y = self.flow(x, y + f.px, w, min(bottom, y + r.randint(4, 14) * lh), heads=0) or y
            y += f.px
        return y

    def grid(self, x, y, w, bottom):
        """A ruled table whose cells have several lines: a cell is read to its end before the next one."""
        r = self.rng; f = self.face(r.uniform(.8, 1)); lh = self.lh(f); pad = f.px * r.uniform(.3, .6); num = r.random() < .6; n = r.randint(1, 60)
        ncol = r.choice([2, 2, 3, 3, 4, 4, 5]); short = ncol > 3 or r.random() < .4; head = r.random() < .35; empty = r.choice([0, 0, .12])
        tries = 0; kinds = [r.choice(["mon", "mon", "en", "my", "both"]) for _ in range(ncol)]; most = r.choice([99, 99, r.randint(1, 8)]); nx = f.width("၁၀၀") + 2 * pad if num else 0
        fr = [r.uniform(.8, 1.3) for _ in kinds]; cw = [(w - nx) * q / sum(fr) for q in fr]; mid = r.random() < .5; out, lines, y0 = [], [y], y
        while len(out) < most:
            cells = [["" if out and r.random() < empty else f.known(q).strip() for q in self.cell(k, short).split("\n")] for k in kinds]
            if not any(any(c) for c in cells): continue
            ls = [[l for t in c if t for l in wrap(t, f, w0 - 2 * pad, 0, self.brk)] for c, w0 in zip(cells, cw)]; h = max(map(len, ls)) * lh + 2 * pad
            tries += 1
            if y + h > bottom or tries > 60: break
            if any(f.width(" ".join(q for q in ws if q)) > c - pad for l, c in zip(ls, cw) for ws, _ in l): continue  # too long a word
            row, cx = [], x + nx
            for c0, l, c in zip(cells, ls, cw):
                l = [([q for q in ws if q], full) for ws, full in l]; t = " ".join(q for q in c0 if q)
                for k, (ws, _) in enumerate(l): f.draw(self.d, cx + pad, y + pad + k * lh + ((h - 2 * pad - len(l) * lh) / 2 if mid else 0), " ".join(ws), 255, int(head and not out))
                row.append(self.rejoin(t, l)); cx += c
            if num: f.draw(self.d, x + pad, y + pad + ((h - 2 * pad - lh) / 2 if mid else 0), to_my(n), 255); row.insert(0, to_my(n)); n += 1
            out.append(row); y += h; lines.append(y)
        if not out: return y
        for q in lines: self.d.line([(x, q), (x + w, q)], fill=255, width=2)
        for q in [x] + [x + nx] * num + [x + nx + sum(cw[:k + 1]) for k in range(len(cw))]: self.d.line([(q, y0), (q, y)], fill=255, width=2)
        self.add("Table", table_text(out), (x, y0, x + w, y))
        return y

    def cell(self, kind, short=False):
        """Text for a cell of a table. A line break stands between a word and its meaning below it."""
        r = self.rng; n = 2 if short else 9
        if kind == "syl": return r.choice(G["syllables"])
        if kind == "both": return words(r, r.randint(1, 3)) + "\n" + r.choice(["({})", "{}"]).format(english(r, 1, 5) if r.random() < .6 else burmese(r, 2, 8))
        return words(r, r.randint(1, n)) if kind == "mon" else english(r, 1, n) if kind == "en" else burmese(r, 2, n + 7)

    def glossary(self, x, y, w, bottom):
        """Words with their meaning in a second column: `word  n. meaning`. The kind of word is printed in italics."""
        r = self.rng; f = self.face(); lh = self.lh(f); out, y0, right = [], y, x
        slanted = [Face(self.body, r.choice(G["italic"]), f.px, self.nga)] if G["italic"] else [f]
        at = x + w * r.uniform(.16, .36); room = x + w - at; extra = r.choice([0, 0, r.uniform(.2, .8)]) * f.px
        for _ in range(r.randint(3, 22)):
            word = f.known(words(r, r.choice([1, 1, 1, 2]))).strip("၊။ ")
            if r.random() < .15: word += "၊ " + f.known(words(r, 1)).strip("၊။ ")
            if not word or f.width(word) > at - x - f.px * .4: continue
            parts = []                                       # (text, is it a mark in italics)
            for k in range(r.choice([1, 1, 1, 2])):
                mark = r.choice(["n.", "n.", "v.", "v.", "adj.", "adv.", "vt.", "vi.", "conj.", "prep."])
                senses = [english(r, 1, 7) for _ in range(r.choice([1, 1, 1, 2, 3]))]
                if not all(senses): break
                text = senses[0] if len(senses) == 1 else " ".join(f"{i}. {s};" for i, s in enumerate(senses, 1)).rstrip(";")
                parts += [(mark, True), (("(" + text + ")") if r.random() < .08 else text, False)]
                if k == 0 and r.random() < .5: parts[-1] = (parts[-1][0] + ";", False)
            todo = [(q, s) for t, s in parts for q in f.known(t).split(" ") if q]
            lines, cur, cw, sp = [], [], 0.0, f.width(" ")
            for q, s in todo:
                qw = (slanted[0] if s else f).width(q)
                if cur and cw + sp + qw > room: lines.append(cur); cur, cw = [], 0.0
                cur.append((q, s, qw)); cw += qw + sp
            if cur: lines.append(cur)
            if not lines or any(sum(c[2] + sp for c in l) > room + sp for l in lines): continue
            if y + (len(lines) - 1) * lh + f.h > bottom: break
            f.draw(self.d, x, y, word, 255)
            for l in lines:
                cx = at
                for q, s, qw in l: (slanted[0] if s else f).draw(self.d, cx, y, q, 255); cx += qw + sp
                right = max(right, cx); y += lh
            out.append(" ".join([word] + [q for q, _ in todo])); y += extra
        if not out: return None
        self.add("Text", "\n".join(out), (x, y0, right, y - extra - lh + f.h))
        return y

    def tables(self):
        """A page of a textbook: ruled tables and lists of words between short paragraphs."""
        r = self.rng; self.kind = "tables"; self.style = {"en": r.choice([.1, .35]), "my": r.choice([0, .2])}
        W = int(self.px * r.uniform(26, 44)); H = int(W * r.uniform(1.1, 1.45)); m = int(self.px * r.uniform(1, 3.5))
        self.canvas(W, H); w, y, bot = W - 2 * m, m, H - m; full = r.random() < .8
        if r.random() < .5: y = self.heading(m, y, w, bot, align=r.choice(["center", "left"]))
        if not full: bot = y + (bot - y) * r.uniform(.4, .9)
        while bot - y > self.px * 4:
            q = r.random(); y0 = y
            if q < .5: y = self.grid(m, y, w, bot)
            elif q < .62: y = self.rows(m + 8, y + 4, w - 16, bot, ["syl"] * r.randint(4, 12), r.randint(1, 6), border=True) or y
            elif q < .8: y = self.glossary(m, y, w, bot) or y
            elif q < .9: y = self.para(m, y, w, bot, r.randint(40, 260)) or y
            else: y = self.para(m, y, w, bot, 0, text=english(r, 8, 45), indent=0) or y
            y += int(self.px * (r.uniform(.4, 1.4) if y > y0 else 2))
        return self

    def unusual(self):
        """Pages on which it is easy to lose one's place: contents, verse in halves, a photo over some of the columns,
        cries that are repeated, tables with several lines in a cell."""
        r = self.rng; self.kind = kind = r.choices(["contents", "halves", "photo", "cries", "grid"], [.2, .2, .25, .15, .2])[0]
        ncol = r.choice([2, 3, 3]) if kind == "photo" else 1
        colw = self.px * (r.uniform(13, 21) if ncol > 1 else r.uniform(22, 36)); gut = int(self.px * r.uniform(.8, 2)); m = int(self.px * r.uniform(1, 4))
        W = int(colw * ncol + gut * (ncol - 1) + 2 * m); H = int(W * (r.uniform(.8, 1.4) if ncol > 1 else r.uniform(1.1, 1.5)))
        self.canvas(W, H); w, y, bot = W - 2 * m, m, H - m
        if kind == "photo":
            if r.random() < .85: y = self.heading(m, y, w, bot, r.uniform(1.2, 2.2), n=r.randint(2, 6))
            span = r.randint(1, ncol - 1); c = r.choice([0, 0, ncol - span]); ph = int((bot - y) * r.uniform(.25, .55)); tops = [int(y)] * ncol
            x0 = int(m + c * (colw + gut)); box = (x0, int(y), int(x0 + span * colw + (span - 1) * gut), int(y) + ph); self.picture(box)
            if r.random() < .6: self.sign(box)
            for q in range(c, c + span): tops[q] += ph + self.px
            last = r.random() < .5
            for q in range(ncol):
                b = bot if q < ncol - 1 or last else tops[q] + (bot - tops[q]) * r.uniform(.4, 1)
                self.flow(int(m + q * (colw + gut)), tops[q], int(colw), b, dense=True, heads=.03)
            return self
        if kind in ("cries", "grid"):
            if r.random() < .5: y = self.flow(m, y, w, y + (bot - y) * r.uniform(.1, .3), heads=.1) or y
            y = getattr(self, kind)(m, int(y) + self.px, w, bot)
            if bot - y > self.px * 8: self.flow(m, int(y) + self.px, w, bot, heads=.05)
            return self
        if kind == "contents":
            if r.random() < .5: y = self.heading(m, y, w, bot, n=1) + self.px
            self.contents(m, y, w, bot - (bot - y) * r.choice([0, 0, r.uniform(0, .5)]))
            return self
        if r.random() < .5:
            bw, bh = int(w * r.uniform(.4, .9)), int(H * r.uniform(.15, .45)); bx = m + (w - bw) // 2; self.picture((bx, y, bx + bw, y + bh)); y += bh + self.px
        if r.random() < .6: y = self.heading(m, y, w, bot)
        y = self.halves(m, y + self.px // 2, w, bot)
        if r.random() < .5: self.flow(m, y, w, bot)
        return self

    def build(self):
        r = self.rng
        share = G["cfg"].get("unusual_share", 0)
        if share and r.random() < share: return self.unusual()
        share = G["cfg"].get("table_share", 0)
        if share and r.random() < share: return self.tables()
        kind = r.choices(["book", "news", "mag", "grammar", "plain"], [.42, .2, .18, .12, .08])[0]
        self.kind = kind
        if kind == "grammar": self.style = {"en": .35, "my": .3}
        ncol = {"news": r.choice([2, 2, 2, 3]), "mag": r.choice([2, 2, 3, 3])}.get(kind, 1)
        self.px = r.randint(22, 27) if ncol > 1 else self.px
        colw = self.px * (r.uniform(13, 23) if ncol > 1 else r.uniform(22, 42))
        gut = int(self.px * r.uniform(1, 2.2)); m = int(self.px * r.uniform(1, 4.2))
        W = int(colw * ncol + gut * (ncol - 1) + 2 * m); H = int(W * r.uniform(1.1, 1.5))
        self.canvas(W, H); w = W - 2 * m; y = int(m * r.uniform(.4, 1)); bot = H - int(m * r.uniform(.5, 1))
        foot = r.random() < (.25 if ncol == 1 else .4)
        if foot: bot -= int(self.px * 2.5)
        full = r.random() < .88
        limit = bot if full else y + (bot - y) * r.uniform(.4, .9)
        if ncol == 1:
            if kind != "plain" and r.random() < .75: y = self.header(m, y, w)
            if kind == "grammar":
                y = self.heading(m, y, w, limit)
                while limit - y > self.px * 3:
                    q = r.random(); y0 = y
                    if q < .4: z = self.para(m, y, w, limit, r.randint(80, 420))
                    elif q < .85: z = self.rows(m, y, w, limit, r.choice([["mon", "ven", "my"], ["mon", "en", "my"], ["en", "my"], ["mon", "en"]]), r.randint(2, 10))
                    elif q < .93: z = self.para(m, y, w, limit, 0, text=english(r, 8, 40))
                    else: z = self.para(m, y, w, limit, 0, text=burmese(r, 15, 70) + "။")
                    if z is None: break
                    y = z + int(self.px * r.uniform(.2, .9))
            else:
                if kind == "book" and r.random() < .15:
                    bw, bh = int(w * r.uniform(.3, .9)), int(H * r.uniform(.12, .35)); bx = m + (w - bw) // 2
                    if y + bh < limit - 200: self.picture((bx, y, bx + bw, y + bh)); y += bh + self.px
                self.flow(m, y, w, limit)
        else:
            if kind == "news" and r.random() < .7: y = self.header(m, y, w) + 6
            elif r.random() < .3: y = self.header(m, y, w)
            arts = r.choice([1, 2, 2, 3]) if kind == "news" else 1
            for a in range(arts):
                end = y + (limit - y) * (1 if a == arts - 1 else r.uniform(.35, .6))
                if end - y < self.px * 8: break
                if r.random() < .85: y = self.heading(m, y, w, end, r.uniform(1.3, 2.6), r.choice(["center", "center", "left"]), r.randint(2, 6))
                tops, bots = [int(y)] * ncol, [int(end)] * ncol
                if r.random() < (.75 if kind == "mag" else .25):
                    span = r.randint(1, ncol); c = r.randint(0, ncol - span)
                    ph = int((end - y) * r.uniform(.2, .55)); x0 = int(m + c * (colw + gut)); x1 = int(x0 + span * colw + (span - 1) * gut)
                    if r.random() < .7 or span > 1:
                        box = (x0, int(y), x1, int(y) + ph)
                        for q in range(c, c + span): tops[q] += ph + self.px
                    else:
                        box = (x0, int(end) - ph, x1, int(end)); bots[c] -= ph + self.px
                    self.pic_after = None; self.picture(box)
                for c in range(ncol):
                    x = int(m + c * (colw + gut)); yy = tops[c]
                    if c == 0 and kind == "news" and r.random() < .4:
                        z = self.para(x, yy, int(colw), bots[c], 0, text=words(r, 1).strip("၊။") or "ကဴ", k=.95, stroke=1, indent=0)
                        z = self.para(x, z or yy, int(colw), bots[c], 0, text=clean(f"{words(r, 1).strip('၊။')} {to_my(r.randint(1, 31))}၊ {to_my(r.randint(1980, 2026))}။"), k=.95, stroke=1, indent=0)
                        yy = (z or yy) + self.px // 2
                    b = bots[c] if c < ncol - 1 or r.random() < .6 else yy + (bots[c] - yy) * r.uniform(.3, 1)
                    self.flow(x, yy, int(colw), b, dense=True, heads=.07)
                    if c and r.random() < .15: self.d.line([(x - gut // 2, tops[c]), (x - gut // 2, bots[c])], fill=255, width=2)
                y = end + self.px * .8
                if a < arts - 1 and r.random() < .6: self.d.line([(m, y - self.px * .4), (W - m, y - self.px * .4)], fill=255, width=2)
        if foot:
            t = to_my(r.randint(1, 300)); t = r.choice([t, f"စရာဲ {t}", f"- {t} -", words(r, r.randint(2, 5)).strip("၊။ ") or t])
            self.para(m, bot + self.px * .8, w, H, 0, "Page-Footer", r.uniform(.8, 1), r.choice(["center", "center", "right", "left"]), clean(t), indent=0)
        return self


# ------------------------------------------------------------------ paper, ink, camera

def paper(p: Page, rng):
    W, H = p.W, p.H; g = np.random.default_rng(rng.getrandbits(32))
    mode = rng.choices(["white", "tint", "old"], [.5, .25, .25])[0]
    if mode == "white": bg = np.array([rng.randint(248, 255)] * 3, np.float32)
    elif mode == "tint": bg = np.array([rng.randint(225, 255), rng.randint(225, 252), rng.randint(215, 250)], np.float32)
    else: v = rng.randint(165, 225); bg = np.array([v, v - rng.randint(0, 14), v - rng.randint(5, 45)], np.float32)
    a = np.empty((H, W, 3), np.float32); a[:] = bg
    if mode != "white":
        s = g.normal(0, 1, (max(2, H // 90), max(2, W // 90))).astype(np.float32)
        a += np.asarray(Image.fromarray(s).resize((W, H), Image.BICUBIC))[..., None] * rng.uniform(2, 9)
    for x0, y0, x1, y1 in p.pics:                       # made-up pictures: shading, shapes, sometimes lettering
        x0, y0, x1, y1 = map(int, (x0, y0, x1, y1)); w, h = x1 - x0, y1 - y0
        if w < 8 or h < 8: continue
        c = 3 if rng.random() < .5 else 1
        t = g.uniform(0, 255, (rng.randint(2, 9), rng.randint(2, 9), c)).astype(np.uint8)
        im = Image.fromarray(t if c == 3 else t[..., 0]).convert("RGB").resize((w, h), Image.BICUBIC); d = ImageDraw.Draw(im)
        for _ in range(rng.randint(3, 40)):
            u, v = rng.randint(0, w), rng.randint(0, h); s = rng.randint(5, max(6, min(w, h) // 3)); col = tuple(int(q) for q in g.integers(0, 255, 3)) if c == 3 else (rng.randint(0, 255),) * 3
            (d.ellipse if rng.random() < .6 else d.rectangle)([u, v, u + s, v + s], fill=col if rng.random() < .7 else None, outline=col)
        band = [(x - x0, y - y0, t, f) for x, y, t, f, b in p.signs if tuple(map(int, b)) == (x0, y0, x1, y1)]
        if band:
            wide = max(f.width(t) for _, _, t, f in band) / 2 + 20
            d.rectangle([w / 2 - wide, band[0][1] - 10, w / 2 + wide, band[-1][1] + band[-1][3].h + 10], fill=(rng.randint(120, 200), rng.randint(0, 60), rng.randint(0, 60)))
            for x, y, t, f in band: f.draw(d, x, y, t, (255, 255, rng.choice([255, 120])))
        a[y0:y1, x0:x1] = np.asarray(im, np.float32)
    v = rng.randint(0, 60); fg = np.array([v, v, v] if rng.random() < .93 else [rng.randint(0, 110) for _ in range(3)], np.float32)
    al = np.asarray(p.img, np.float32)[..., None] / 255
    if mode != "white" and rng.random() < .4: al = al * rng.uniform(.6, .95)
    a = a * (1 - al) + fg * al
    if rng.random() < .15:                               # grey band behind the header
        b = p.blocks[0]["box"]; y0, y1 = int(max(0, b[1] - 5)), int(b[3] + 5); a[y0:y1] = np.minimum(a[y0:y1], a[y0:y1] * .86)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), mode


def degrade(img, p: Page, rng, mode):
    """Bring the page to the size and quality of a web scan; returns the picture and the scale."""
    g = np.random.default_rng(rng.getrandbits(32)); W, H = img.size
    if rng.random() < .22:
        t = rng.choice(["www.example.com", english(rng, 1, 3)]); f = load_font(p.latin, 0, int(W * rng.uniform(.04, .08)))
        lay = Image.new("L", (int(f.getlength(t)) + 20, f.size * 2), 0); ImageDraw.Draw(lay).text((10, 0), t, font=f, fill=rng.randint(50, 130))
        lay = lay.rotate(rng.choice([45, 55, 60, 30, -45]), expand=True); img.paste(rng.choice([(230, 60, 60), (230, 60, 60), (120, 120, 120)]), (rng.randint(-50, max(1, W - 200)), rng.randint(0, max(1, H - 300))), lay)
    fin = p.px * 0 + (rng.uniform(12, 17) if rng.random() < .6 else rng.uniform(17, 30))      # letter size in the final picture
    s = min(1.15, fin / p.px); scan = rng.random() < .33 and mode == "white"
    if scan:                                             # black and white photocopy
        k = max(s, rng.uniform(.75, 1)); q = img.convert("L").resize((int(W * k), int(H * k)), Image.LANCZOS)
        a = np.asarray(q, np.float32) + g.normal(0, rng.uniform(3, 14), (q.height, q.width))
        a = np.asarray(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(rng.uniform(.3, .9))), np.float32)
        a = np.where(a < rng.uniform(95, 185), 0, 255).astype(np.uint8)
        for _ in range(rng.randint(0, 70)):
            u, v, z = rng.randrange(a.shape[1]), rng.randrange(a.shape[0]), rng.randint(1, 3); a[v:v + z, u:u + z] = 0
        if rng.random() < .3: a[:, -rng.randint(1, 4):] = 0
        rgb = np.asarray(img.resize((a.shape[1], a.shape[0])), np.int16); red = (rgb[..., 0] - rgb[..., 1]) > 40
        img = np.repeat(a[..., None], 3, 2); img[red] = rgb[red].astype(np.uint8); img = Image.fromarray(img)
    if rng.random() < .3:
        img = img.rotate(rng.uniform(-.9, .9), resample=Image.BICUBIC, fillcolor=tuple(np.asarray(img)[3, 3].tolist()))
    img = img.resize((max(64, int(W * s)), max(64, int(H * s))), rng.choice([Image.LANCZOS, Image.BICUBIC, Image.BILINEAR, Image.BOX]))
    if rng.random() < .25: img = img.filter(ImageFilter.GaussianBlur(rng.uniform(.2, .55 if fin < 17 else .9)))
    if rng.random() < .2: img = img.filter(ImageFilter.UnsharpMask(1.2, rng.randint(40, 140), 2))
    if rng.random() < .25: img = ImageEnhance.Contrast(img).enhance(rng.uniform(.65, 1.3))
    if rng.random() < .2:
        a = np.asarray(img, np.float32); img = Image.fromarray(np.clip(a + g.normal(0, rng.uniform(2, 8), a.shape), 0, 255).astype(np.uint8))
    if rng.random() < .2: img = img.convert("L").convert("RGB")
    if rng.random() < .35:
        b = io.BytesIO(); img.save(b, "JPEG", quality=rng.randint(45, 90)); img = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    return img, s


# ------------------------------------------------------------------ records

def esc(t):
    """Label of one block. A block of `| cell | cell |` lines is a table."""
    if rows := table_rows(t): return table_html(rows)
    return "<p>" + "<br>".join(html.escape(l, quote=False) for l in t.split("\n")) + "</p>"


def layout_json(blocks, W, H):
    e = []
    for b in blocks:
        x0, y0, x1, y1 = b["box"]; n = len(b["text"] or "")
        q = [max(0, min(1000, round(v))) for v in (x0 / W * 1000, y0 / H * 1000, x1 / W * 1000, y1 / H * 1000)]
        e.append({"label": b["label"], "bbox": " ".join(map(str, q)), "count": max(10, round(n / 10) * 10) if b["text"] else 0})
    return json.dumps(e, ensure_ascii=False)


def init(stage, split, cfg, lines, train_lines, fonts, latin, en, my):
    inv = sorted({s for l in train_lines for w in l.split(" ") for s in syllables(w) if "\u1000" <= s[0] <= "\u102a" or "\u105a" <= s[0] <= "\u105d"})
    G["italic"] = sorted(str(p) for p in (INPUT / "latin" / "italic").glob("*.ttf"))
    G.update(stage=stage, split=split, cfg=cfg, lines=lines, fonts=fonts, latin=latin, en=en, my=my, syllables=inv,
             random_share=cfg["random_share"] if split == "train" else 0)


def make(i):
    split = G["split"]
    for t in range(8):
        rng = random.Random(f"page/{split}/{i}/{t}")
        try: p = Page(rng, i).build()
        except (IndexError, ValueError, ZeroDivisionError): continue
        text = [b for b in p.blocks if b["text"]]
        if text and 60 < sum(len(b["text"]) for b in text) < G["cfg"]["max_chars"]: break
    else: return []
    img, mode = paper(p, rng); img, s = degrade(img, p, rng, mode)
    path = Path(split) / f"{i // 1000:03d}" / f"{i:06d}.png"; dst = IMAGES / G["stage"] / path
    dst.parent.mkdir(parents=True, exist_ok=True); img.save(dst, compress_level=1)
    up = up_factor(*img.size); base = {"kind": p.kind, "font": p.body["family"], "px": round(p.px * s, 1), "up": round(up, 3)}
    out = [{"id": f"page-{split}-{i:06d}", "task": "page", "image": str(path), "prompt": BLOCK_PROMPT, "size": list(img.size),
            "target": "".join(esc(b["text"]) for b in text), **base}]
    if rng.random() < G["cfg"]["layout_share"]:
        out.append({**out[0], "id": f"layout-{split}-{i:06d}", "task": "layout", "prompt": LAYOUT_PROMPT, "target": layout_json(p.blocks, p.W, p.H)})
    if rng.random() < G["cfg"]["block_share"]:
        for b in rng.sample(text, min(2, len(text))):
            x0, y0, x1, y1 = (v * s for v in b["box"]); q = lambda: rng.uniform(0, 6)
            c = (max(0, int(x0 - q())), max(0, int(y0 - q())), min(img.width, int(x1 + q() + 1)), min(img.height, int(y1 + q() + 1)))
            if c[2] - c[0] < 12 or c[3] - c[1] < 8: continue
            f = path.with_name(f"{i:06d}_{len(out)}.png"); im = img.crop(c); im.save(IMAGES / G["stage"] / f)
            out.append({"id": f"block-{split}-{i:06d}-{len(out)}", "task": "block", "image": str(f), "prompt": BLOCK_PROMPT, "size": list(im.size), "target": esc(b["text"]), **base})
    return out


def render(cfg, stage, split, indexes, workers=0):
    """Draw pages into work/images/<stage>/ and return their records."""
    rc = cfg["page"]["render"]
    read = lambda s: (CORPUS / f"{s}.txt").read_text(encoding="utf-8").splitlines()
    fonts = [{"path": str(ROOT / f["path"]), "family": f["family"], "cmap": letters_of(str(ROOT / f["path"]))}
             for f in json.loads(FONTS_JSON.read_text(encoding="utf-8")) if f["ok"]]
    latin = sorted(str(p) for p in (INPUT / "latin").glob("*.ttf"))
    shutil.rmtree(IMAGES / stage / split, ignore_errors=True)
    records, n = [], 0
    with get_context("spawn").Pool(workers or min(16, max(1, (os.cpu_count() or 2) - 1)), init,
                                   (stage, split, rc, read(split), read("train"), fonts, latin, read("en"), read("my"))) as pool:
        for recs in pool.imap(make, indexes, chunksize=8):
            n += bool(recs)
            records += recs
            if n % 1000 == 0 and n: print(f"  {split} {n}/{len(indexes)}", flush=True)
    print(f"{stage} {split}: {n} pages, {len(records)} records", flush=True)
    return records


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")


def check_inputs():
    require_shaping()
    if not FONTS_JSON.exists():
        sys.exit("Run ./mon text first")
    if not ((CORPUS / "en.txt").exists() and (CORPUS / "my.txt").exists() and any((INPUT / "latin").glob("*.ttf"))):
        sys.exit("Run .venv/bin/python scripts/get_page_extras.py first, then ./mon text")


def main(cfg):
    """`./mon render page`: computer-made pages only."""
    check_inputs()
    for split in ("val", "test", "train"):
        write_jsonl(IMAGES / "page" / f"{split}.jsonl", render(cfg, "page", split, range(cfg["page"]["render"][split])))
    print(f"\u2705 Images are ready. A Mon reader should compare some of them with the text: {rel(IMAGES / 'page')}")


# ------------------------------------------------------------------ last stage: real pages

def real_pages(split):
    """(image, text) for each pair in input/pages/<split>/."""
    out = []
    for img in sorted(p for p in (INPUT / "pages" / split).glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")):
        txt = img.with_suffix(".txt")
        if txt.exists(): out.append((img, txt.read_text(encoding="utf-8-sig")))
        else: print(f"  {img.name}: skipped, no {txt.name}")
    return out


def curly(t):
    """Straight quotes -> the curly ones printed on the page, opening and closing in turn."""
    out, n = "", {'"': 0, "'": 0}
    for c in t:
        if c in n: out += {'"': "\u201c\u201d", "'": "\u2018\u2019"}[c][n[c] % 2]; n[c] += 1
        else: out += c
    return out


def page_target(text, keep_lines=False):
    """Typed text of a page -> label. A blank line starts a new paragraph, and so does a line break unless `keep_lines`."""
    target = ""
    for block in re.split(r"\n\s*\n", curly(text)):
        lines = [normalize(l) for l in block.split("\n") if l.strip()]
        if lines: target += esc("\n".join(lines)) if keep_lines or table_rows("\n".join(lines)) else "".join(map(esc, lines))
    return target


def altered(img, r, crop_top=True):
    """A copy of a real page as another scan might show it."""
    W, H = img.size
    c = [r.randint(0, 6) for _ in range(4)]
    if r.random() < .5: img = img.crop((c[0], c[1] if crop_top else 0, W - c[2], H - c[3]))
    if r.random() < .5: img = img.rotate(r.uniform(-.8, .8), resample=Image.BICUBIC, fillcolor=img.getpixel((3, img.height // 2)))
    s = r.uniform(.85, 1.6)
    img = img.resize((int(img.width * s * r.uniform(.96, 1.04)), int(img.height * s)), r.choice([Image.LANCZOS, Image.BICUBIC, Image.BILINEAR]))
    if r.random() < .3: img = img.filter(ImageFilter.GaussianBlur(r.uniform(.2, .6)))
    if r.random() < .4: img = ImageEnhance.Contrast(img).enhance(r.uniform(.7, 1.3))
    if r.random() < .4: img = ImageEnhance.Brightness(img).enhance(r.uniform(.8, 1.05))
    if r.random() < .4:
        b = io.BytesIO(); img.save(b, "JPEG", quality=r.randint(45, 90)); img = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    return img


def unreadable(path):
    """Black and white copies whose strokes broke up: nobody could read them, so they only teach guessing."""
    a = np.asarray(Image.open(path).convert("L"))
    two_tone = ((a < 8) | (a > 247)).mean()
    d = a < 128
    core = (d[:-1, :-1] & d[1:, :-1] & d[:-1, 1:] & d[1:, 1:]).sum() / max(1, d.sum())  # share of dark pixels inside strokes
    return bool(two_tone > .985 and core < .4)


def listed(names):
    """"000055-000057 000060" -> the three numbers of the range and the single one."""
    out = set()
    for part in names.split():
        a, _, b = part.partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return out


def real_lines(rc):
    """(image, label) of the crops in input/real/ that config.toml names for training."""
    from .evaluate import real_records
    use = listed(rc.get("real_lines", "")) - listed(rc.get("real_lines_left_out", ""))
    return [(Path(r["image_path"]), r["target"]) for r in real_records()
            if r["id"].isdigit() and int(r["id"]) in use] if use else []


def final(cfg):
    """`./mon render final`: altered copies of the real pages in input/pages/train/ and of the pages corrected in
    `./mon feedback`, mixed with new computer-made pages and images of the earlier stages. Pages in
    input/pages/test/ are only compared with the corrected ones, so that no test page is trained on."""
    from . import feedback
    check_inputs()
    rc, out = cfg["final"]["render"], IMAGES / "final"
    # (name, image, label, copies, whether the top edge may be cropped)
    pages = [(i.stem, i, page_target(t, i.stem in rc["keep_lines"]), rc["copies"], i.stem not in rc["text_at_top_edge"])
             for i, t in real_pages("train")]
    corrected = feedback.pages("train")
    share = min(rc["copies"], max(1, rc["feedback"] // max(1, len(corrected))))
    pages += [(i.stem, i, target, share, False) for i, target in corrected]
    crops = real_lines(rc)
    if not pages and not crops: sys.exit("No pair of image and text in input/pages/train/ yet, and no checked page in ./mon feedback")
    for need in ("page", *rc["extra"]):
        if not (IMAGES / need / "train.jsonl").exists(): sys.exit(f"Run ./mon render {need} first")
    first = cfg["page"]["render"]["train"]  # number the new pages after those of the page stage, so that none repeats
    made = render(cfg, "final", "train", range(first, first + rc["train"]))
    records = [r for r in made if not unreadable(out / r["image"])]
    print(f"left out {len(made) - len(records)} unreadable images")
    folder = out / "real"; shutil.rmtree(folder, ignore_errors=True); folder.mkdir(parents=True)
    for img, target in crops:
        line = Image.open(img).convert("RGB")
        for k in range(rc["real_line_copies"]):
            r = random.Random(f"line/{img.stem}/{k}")
            im = altered(line, r, False)
            if r.random() < .4: im = im.resize((max(32, int(im.width * .62)), max(16, int(im.height * .62))), Image.BOX)
            name = f"line_{img.stem}_{k:03d}.png"; im.save(folder / name, compress_level=1)
            records.append({"id": f"crop-{img.stem}-{k}", "task": "line", "image": f"real/{name}", "prompt": BLOCK_PROMPT,
                            "size": list(im.size), "target": target, "font": "real"})
    for stem, img, target, copies, crop_top in pages:
        page = Image.open(img).convert("RGB"); big = math.sqrt(PAGE_PX / (page.width * page.height))
        if big < 1: page = page.resize((int(page.width * big), int(page.height * big)), Image.LANCZOS)  # large scans
        for k in range(copies):
            im = altered(page, random.Random(f"{stem}/{k}"), crop_top)
            name = f"{stem}_{k:03d}.png"; im.save(folder / name, compress_level=1)
            records.append({"id": f"real-{stem}-{k}", "task": "page", "image": f"real/{name}", "prompt": BLOCK_PROMPT,
                            "size": list(im.size), "target": target, "font": "real", "up": round(up_factor(*im.size), 3)})
    records = vary_size(records, rc.get("small_share", 0))
    for name, n in rc["extra"].items():
        old = [json.loads(l) for l in (IMAGES / name / "train.jsonl").open(encoding="utf-8")]
        records += [{**r, "image": f"../{name}/{r['image']}"} for r in random.Random(3).sample(old, min(n, len(old)))]
    val = [json.loads(l) for l in (IMAGES / "page" / "val.jsonl").open(encoding="utf-8")]
    val = [{**r, "image": f"../page/{r['image']}"} for r in val if not unreadable(IMAGES / "page" / r["image"])]
    for name, recs in (("train", records), ("val", val)):
        write_jsonl(out / f"{name}.jsonl", [{**r, "target": tidy(r["target"])} for r in recs])
    print(f"\u2705 final: {len(records)} training images, {sum(p[3] for p in pages)} of them copies of "
          f"{len(pages)} real pages ({len(corrected)} from feedback), and copies of {len(crops)} real lines")
