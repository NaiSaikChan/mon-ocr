"""Find the running header and footer of each page of a book: page numbers, book titles, chapter names.

Nothing is read here. A line at the top or bottom edge belongs to the header or footer when its picture comes back at
the same height on pages nearby, or when it is as short as a page number and other pages have one there too.
"""

from __future__ import annotations

import numpy as np

HEIGHT = 1000  # pages are compared at this height in pixels
NEAR = 6  # pages before and after that a page is compared with
TOP, BOTTOM = 0.16, 0.84  # headers end above, footers start below
SAME, SAME_SHORT = 0.6, 0.72  # correlation of two pictures of the same words; short words look alike more easily
WIDE, NARROW = 0.07, 0.1  # a title is at least, a page number at most this share of the page width
SHORT = 0.18
LEVEL = 14  # pixels that a page number may move up or down from page to page
SHIFT_Y, SHIFT_X = 30, 45  # the same for a title, which is also compared by its shape


def ink(gray: np.ndarray) -> np.ndarray:
    """True where something is printed, on white and on yellowed paper."""
    paper = float(np.median(gray))
    noise = float(np.percentile(gray, 90)) - paper
    dark = gray < paper - max(50.0, 2.5 * noise)
    side, edge = int(gray.shape[1] * 0.03), int(gray.shape[0] * 0.006)
    dark[:, :side] = dark[:, -side:] = dark[:edge] = dark[-edge:] = False  # shadows at the edges of a scan
    return dark


def runs(on: np.ndarray, gap: int) -> list[tuple[int, int]]:
    """Stretches of True, joined when at most `gap` apart."""
    where = np.flatnonzero(on)
    if not len(where):
        return []
    cuts = np.flatnonzero(np.diff(where) > gap + 1)
    return list(zip(where[np.r_[0, cuts + 1]].tolist(), (where[np.r_[cuts, len(where) - 1]] + 1).tolist()))


def lines(dark: np.ndarray) -> list[tuple[int, int]]:
    """Rows of each printed line. Specks of dirt are left out."""
    return [(a, b) for a, b in runs(dark.sum(1) >= 3, 3) if b - a >= 5 and dark[a:b].sum() >= 14]


def parts(dark: np.ndarray, line: tuple[int, int]) -> list[tuple[int, int]]:
    """Columns of the pieces of a line that stand apart, such as a title and a page number."""
    found = runs(dark[line[0]:line[1]].any(0), int(dark.shape[1] * 0.035))
    return [(a, b) for a, b in found if dark[line[0]:line[1], a:b].sum() >= 10]


def alike(piece: np.ndarray, area: np.ndarray) -> float:
    """Best correlation of `piece` with any place in `area`."""
    h, w = piece.shape
    if area.shape[0] < h or area.shape[1] < w:
        return 0.0
    p = piece - piece.mean()
    size = [area.shape[0] + h, area.shape[1] + w]
    cross = np.fft.irfft2(np.fft.rfft2(area, size) * np.conj(np.fft.rfft2(p, size)), size)
    total = np.pad(area, ((1, 0), (1, 0))).cumsum(0).cumsum(1)  # the pages are 0 or 1, so squares are the same
    s = total[h:, w:] - total[:-h, w:] - total[h:, :-w] + total[:-h, :-w]
    spread = np.sqrt(np.maximum(s - s * s / (h * w), 1e-6) * max((p * p).sum(), 1e-6))
    return float((cross[:s.shape[0], :s.shape[1]] / spread).max())


def blur(a: np.ndarray) -> np.ndarray:
    """Thicker strokes, so that a small shift between two scans matters less."""
    b = a.copy()
    b[1:] |= a[:-1]
    b[:, 1:] |= a[:, :-1]
    return b


def repeated(page: np.ndarray, line: tuple[int, int], others: list[np.ndarray]) -> bool:
    """Whether a title in this line comes back on two other pages, or a page number stands here on half of them.

    One page is not enough: a verse or a table can start two pages with the same line.
    """
    height, width = page.shape
    a, b = max(0, line[0] - 1), line[1] + 1
    pieces = parts(page, line)
    for x0, x1 in pieces:
        if x1 - x0 < WIDE * width:
            continue
        piece = blur(page[a:b, x0:x1]).astype(np.float32)
        same = SAME if x1 - x0 >= SHORT * width else SAME_SHORT
        times = 0
        for other in others:
            area = other[max(0, a - SHIFT_Y):b + SHIFT_Y, max(0, x0 - SHIFT_X):x1 + SHIFT_X]
            times += bool(area.any()) and alike(piece, blur(area).astype(np.float32)) >= same
            if times >= min(2, len(others)):
                return True
    if not pieces or any(x1 - x0 > NARROW * width for x0, x1 in pieces) or len(pieces) > 2 or b - a > height * 0.035:
        return False
    middle, level = (a + b) / 2, 0
    for other in others:
        for l in lines(other[max(0, a - 40):b + 40]):
            shift = max(0, a - 40)
            p = parts(other, (l[0] + shift, l[1] + shift))
            if abs((l[0] + l[1]) / 2 + shift - middle) <= LEVEL and 0 < len(p) <= 2 and all(
                    x1 - x0 <= NARROW * width for x0, x1 in p):
                level += 1
                break
    return level >= max(2, len(others) / 2)


def body(page: np.ndarray, others: list[np.ndarray]) -> tuple[float, float]:
    """Where the text between header and footer starts and ends, as shares of the page height."""
    height = page.shape[0]
    found = lines(page)
    cuts = []
    for edge in (found, found[::-1]):
        top = edge is found
        kept, skipped = None, 0
        for i, line in enumerate(edge):
            if (line[1] > TOP * height) if top else (line[0] < BOTTOM * height):
                break
            if repeated(page, line, others):
                dark = page[line[0]:line[1]].sum()
                if skipped > dark * 0.5:  # real text lies outside of it, so this is not a header
                    break
                kept, skipped = i, 0
            else:
                skipped += page[line[0]:line[1]].sum()
        if kept is None:
            cuts.append(0.0 if top else 1.0)
            continue
        line = edge[kept]
        inner = edge[kept + 1] if kept + 1 < len(edge) else None
        if top:
            cuts.append((line[1] + (min(inner[0] - line[1], 30) / 2 if inner else 2)) / height)
        else:
            cuts.append((line[0] - (min(line[0] - inner[1], 30) / 2 if inner else 2)) / height)
    return (cuts[0], cuts[1]) if cuts[0] < cuts[1] else (0.0, 1.0)


def bodies(pages: dict[int, np.ndarray]) -> dict[int, tuple[float, float]]:
    """Page number -> `body`, for gray pictures that are HEIGHT pixels high."""
    dark = {n: ink(g) for n, g in pages.items()}
    full = {n for n, d in dark.items() if d.any()}
    return {n: body(d, [dark[m] for m in sorted(full) if m != n and abs(m - n) <= NEAR]) if n in full else (0.0, 1.0)
            for n, d in dark.items()}
