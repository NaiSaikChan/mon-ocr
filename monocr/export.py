"""Writes a document of `./mon app` as plain text, Word, EPUB or PDF.

Only the standard library and the font libraries that Mon OCR already has are used. The font Pyidaungsu goes into every
Word, EPUB and PDF file, because most computers and readers have no font that stacks Mon letters correctly.
"""

from __future__ import annotations

import html
import io
import re
import unicodedata
import uuid
import zipfile
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from itertools import groupby

from PIL import Image

from .config import INPUT
from .text import plain, styled, syllables, table_rows

FONT = INPUT / "fonts" / "Pyidaungsu-2.5_Regular.ttf"
SPARE_FONT = INPUT / "fonts" / "Padauk-Regular.ttf"  # for the few characters that the first one lacks
FAMILY = "Pyidaungsu"
HEADINGS = ("Section-Header", "Title")
LANGUAGES = ("mnw", "my", "en")  # what a book can be marked as; the first one if the user does not say


@dataclass
class Book:
    title: str
    author: str = ""
    pages: list[tuple[str, list[tuple[bool, str]]]] = field(default_factory=list)  # (page name, [(is a heading, text)])
    new_pages: bool = True  # each scanned page starts a new page
    language: str = LANGUAGES[0]
    year: str = ""  # up to four digits
    cover: bytes = b""  # a JPEG picture

    def full_pages(self):
        return [(name, blocks) for name, blocks in self.pages if blocks]


def fitted(cover: bytes, wide: float, high: float) -> tuple[float, float]:
    """Width and height of the cover when it is as large as this space allows."""
    with Image.open(io.BytesIO(cover)) as im:
        scale = min(wide / im.width, high / im.height)
        return im.width * scale, im.height * scale


def clean(text: str) -> str:
    """Without control characters, which are not allowed in XML."""
    return "".join(c for c in text if c == "\n" or unicodedata.category(c) not in ("Cc", "Cs"))


def file_name(name: str, ext: str) -> str:
    """A name that Windows, macOS and Linux accept."""
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', " ", name).strip(" .")
    name = re.sub(rf"\.{ext}$", "", re.sub(r"\s+", " ", name), flags=re.I).strip(" .") or "mon-ocr"
    while len(name.encode()) > 240 - len(ext):  # file systems count bytes, and a Mon letter has three
        name = name[:-1]
    return f"{name}.{ext}"


# --------------------------------------------------------------------------- plain text

def to_txt(book: Book) -> bytes:
    pages = ["\n\n".join(plain(t) for _, t in blocks) for _, blocks in book.full_pages()]
    if book.new_pages:
        pages = [f"[{name}]\n\n{text}" for (name, _), text in zip(book.full_pages(), pages)]
    return (("\n\n\n" if book.new_pages else "\n\n").join(pages) + "\n").encode()


# --------------------------------------------------------------------------- Word

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" ' \
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
OFFICE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def hidden_font(data: bytes, key: uuid.UUID) -> bytes:
    """Word wants the first 32 bytes of an embedded font mixed with its key (ECMA-376, 17.8.1)."""
    k = key.bytes[::-1]
    return bytes(b ^ k[i % 16] for i, b in enumerate(data[:32])) + data[32:]


def word_runs(text: str, esc) -> str:
    """The text with its line breaks, bold and italic. Mon letters look at the settings that end in Cs."""
    out = []
    for bold, italic, piece in styled(text):
        look = "<w:b/><w:bCs/>" * bold + "<w:i/><w:iCs/>" * italic
        lines = "<w:br/>".join(f'<w:t xml:space="preserve">{esc(l)}</w:t>' if l else "" for l in piece.split("\n"))
        out.append(f"<w:r>{f'<w:rPr>{look}</w:rPr>' if look else ''}{lines}</w:r>")
    return "".join(out)


def word_table(rows: list[list[str]], esc) -> str:
    """A table with lines. The empty paragraph after it keeps two tables apart."""
    wide = 9298 // len(rows[0])  # the width between the margins, in twentieths of a point
    lines = "".join(f'<w:{side} w:val="single" w:sz="4" w:space="0" w:color="808080"/>'
                    for side in ("top", "left", "bottom", "right", "insideH", "insideV"))
    cell = lambda t: (f'<w:tc><w:tcPr><w:tcW w:w="{wide}" w:type="dxa"/></w:tcPr><w:p><w:pPr><w:spacing w:after="0"/></w:pPr>'
                      f"{word_runs(t, esc)}</w:p></w:tc>")
    return (f'<w:tbl><w:tblPr><w:tblW w:w="{wide * len(rows[0])}" w:type="dxa"/><w:tblBorders>{lines}</w:tblBorders></w:tblPr><w:tblGrid>'
            + f'<w:gridCol w:w="{wide}"/>' * len(rows[0]) + "</w:tblGrid>"
            + "".join(f'<w:tr><w:trPr><w:cantSplit/></w:trPr>{"".join(map(cell, r))}</w:tr>' for r in rows) + "</w:tbl><w:p/>")


def word_cover(book: Book, esc) -> str:
    """The cover on a page of its own, in the middle of the sheet and as large as it allows."""
    size = [round(v * 12700) for v in fitted(book.cover, *A4)]  # Word counts 12700 to a point
    ext = 'cx="%d" cy="%d"' % tuple(size)
    place = "".join(f'<wp:position{d} relativeFrom="page"><wp:align>center</wp:align></wp:position{d}>' for d in "HV")
    drawing = "http://schemas.openxmlformats.org/drawingml/2006"
    return (f'<w:p><w:r><w:drawing><wp:anchor xmlns:wp="{drawing}/wordprocessingDrawing" distT="0" distB="0" distL="0" distR="0" '
            'simplePos="0" relativeHeight="1" behindDoc="0" locked="0" layoutInCell="1" allowOverlap="1"><wp:simplePos x="0" y="0"/>'
            f'{place}<wp:extent {ext}/><wp:wrapNone/><wp:docPr id="1" name="Cover" descr="{esc(book.title)}"/><wp:cNvGraphicFramePr/>'
            f'<a:graphic xmlns:a="{drawing}/main"><a:graphicData uri="{drawing}/picture"><pic:pic xmlns:pic="{drawing}/picture">'
            '<pic:nvPicPr><pic:cNvPr id="1" name="cover.jpg"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="rId5"/>'
            f'<a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext {ext}/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:anchor>'
            '</w:drawing></w:r></w:p>')


def to_docx(book: Book) -> bytes:
    esc = lambda t: html.escape(clean(t), quote=False)
    fonts = "".join(f' w:{k}="{FAMILY}"' for k in ("ascii", "hAnsi", "eastAsia", "cs"))
    body = [word_cover(book, lambda t: html.escape(clean(t)))] if book.cover else []
    for n, (_, blocks) in enumerate(book.full_pages()):
        for i, (heading, text) in enumerate(blocks):
            style = '<w:pStyle w:val="Heading1"/>' if heading else ""
            new = "<w:pageBreakBefore/>" if not i and (book.new_pages if n else book.cover) else ""
            if rows := table_rows(text):
                body.append((f"<w:p><w:pPr>{new}</w:pPr></w:p>" if new else "") + word_table(rows, esc))
                continue
            body.append(f"<w:p><w:pPr>{style}{new}</w:pPr>{word_runs(text, esc)}</w:p>")
    document = (f'{XML}<w:document {W}><w:body>{"".join(body)}<w:sectPr><w:footerReference w:type="default" r:id="rId4"/>'
                '<w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1304" w:right="1304" w:bottom="1304" w:left="1304" '
                'w:header="708" w:footer="708" w:gutter="0"/>' + ('<w:pgNumType w:start="0"/><w:titlePg/>' if book.cover else "")  # no number on it
                + "</w:sectPr></w:body></w:document>")
    styles = (f'{XML}<w:styles {W}><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts{fonts}/><w:sz w:val="24"/><w:szCs w:val="24"/>'
              '<w:lang w:val="en-US" w:bidi="my-MM"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="160" '
              'w:line="460" w:lineRule="atLeast"/></w:pPr></w:pPrDefault></w:docDefaults>'
              '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>'
              '<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/>'
              '<w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:spacing w:before="280" w:after="140" w:line="620" w:lineRule="atLeast"/>'
              '<w:outlineLvl w:val="0"/></w:pPr><w:rPr><w:sz w:val="32"/><w:szCs w:val="32"/></w:rPr></w:style></w:styles>')
    footer = (f'{XML}<w:ftr {W}><w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r>'
              '<w:instrText xml:space="preserve"> PAGE </w:instrText></w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r>'
              '<w:r><w:t>1</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p></w:ftr>')
    key = uuid.uuid4()
    table = (f'{XML}<w:fonts {W}><w:font w:name="{FAMILY}"><w:charset w:val="00"/><w:family w:val="auto"/>'
             f'<w:pitch w:val="variable"/><w:embedRegular r:id="rId1" w:fontKey="{{{str(key).upper()}}}"/></w:font></w:fonts>')
    relations = lambda *items: (f'{XML}<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                                + "".join(f'<Relationship Id="rId{i}" Type="{t}" Target="{f}"/>' for i, (t, f) in
                                          enumerate(items, 1)) + "</Relationships>")
    word = "application/vnd.openxmlformats-officedocument.wordprocessingml."
    types = (f'{XML}<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
             '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
             '<Default Extension="xml" ContentType="application/xml"/>'
             '<Default Extension="jpg" ContentType="image/jpeg"/>'
             '<Default Extension="odttf" ContentType="application/vnd.openxmlformats-officedocument.obfuscatedFont"/>'
             + "".join(f'<Override PartName="/word/{f}.xml" ContentType="{word}{t}+xml"/>' for f, t in (
                 ("document", "document.main"), ("styles", "styles"), ("settings", "settings"), ("fontTable", "fontTable"),
                 ("footer1", "footer")))
             + '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
             '<Override PartName="/docProps/custom.xml" ContentType="application/vnd.openxmlformats-officedocument.custom-properties+xml"/>'
             "</Types>")
    time = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    core = (f'{XML}<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
            f'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><dc:title>{esc(book.title)}</dc:title>'
            f'<dc:creator>{esc(book.author)}</dc:creator><dc:language>{book.language}</dc:language><dcterms:created xsi:type="dcterms:W3CDTF">{time}</dcterms:created>'
            "</cp:coreProperties>")
    # Word has no field for the year of a book: it goes to the user's own properties.
    year = ('<property fmtid="{D5CDD505-2E9C-101B-9397-08002B2CF9AE}" pid="2" name="Year">'
            f"<vt:lpwstr>{book.year}</vt:lpwstr></property>") if book.year else ""
    custom = (f'{XML}<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/custom-properties" '
              f'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">{year}</Properties>')
    parts = [("styles", "styles.xml"), ("settings", "settings.xml"), ("fontTable", "fontTable.xml"), ("footer", "footer1.xml")]
    if book.cover:
        parts.append(("image", "media/cover.jpg"))
    return packed([
        ("[Content_Types].xml", types),
        ("_rels/.rels", relations((f"{OFFICE}/officeDocument", "word/document.xml"), (
            "http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties", "docProps/core.xml"),
            (f"{OFFICE}/custom-properties", "docProps/custom.xml"))),
        ("docProps/core.xml", core), ("docProps/custom.xml", custom), ("word/document.xml", document), ("word/styles.xml", styles),
        ("word/settings.xml", f"{XML}<w:settings {W}><w:embedTrueTypeFonts/></w:settings>"),
        ("word/fontTable.xml", table), ("word/footer1.xml", footer),
        ("word/_rels/document.xml.rels", relations(*((f"{OFFICE}/{t}", f) for t, f in parts))),
        *([("word/media/cover.jpg", book.cover)] if book.cover else []),
        ("word/_rels/fontTable.xml.rels", relations((f"{OFFICE}/font", "fonts/font1.odttf"))),
        ("word/fonts/font1.odttf", hidden_font(FONT.read_bytes(), key))])


def packed(files: list[tuple[str, str | bytes]], first: tuple[str, str] | None = None) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        if first:  # EPUB: the first file is not compressed
            z.writestr(first[0], first[1], zipfile.ZIP_STORED)
        for name, data in files:
            z.writestr(name, data)
    return out.getvalue()


# --------------------------------------------------------------------------- EPUB

CHAPTER = 3000  # a heading starts a new file when the one before has at least this many characters


def chapters(book: Book) -> list[list[tuple[str, bool, str]]]:
    """Files of (page name, is a heading, text). A new file starts on a new page of the reader."""
    out = []
    for name, blocks in book.full_pages():
        for i, (heading, text) in enumerate(blocks):
            size = sum(len(t) for *_, t in out[-1]) if out else 0
            if not out or (i == 0 if book.new_pages else heading and size >= CHAPTER or size > 60000):
                out.append([])
            out[-1].append((name, heading, text))
    return out


def to_epub(book: Book) -> bytes:
    esc = lambda t: html.escape(clean(t), quote=True)
    look = lambda text: "".join("<b>" * b + "<i>" * i + esc(t).replace("\n", "<br/>") + "</i>" * i + "</b>" * b for b, i, t in styled(text))
    title = esc(book.title) or "Mon OCR"
    page = lambda name, body, more="": (
        f'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE html>\n<html xmlns="http://www.w3.org/1999/xhtml"{more} '
        f'xml:lang="{book.language}" lang="{book.language}"><head><meta charset="UTF-8"/><title>{name}</title>'
        f'<link rel="stylesheet" type="text/css" href="style.css"/></head><body>{body}</body></html>')
    files, entries, number = [], [], 0
    for n, blocks in enumerate(chapters(book), 1):
        body = []
        for name, heading, text in blocks:
            if rows := table_rows(text):
                body.append("<table>" + "".join(f"<tr>{''.join(f'<td>{look(c)}</td>' for c in r)}</tr>" for r in rows) + "</table>")
                continue
            lines = look(text)
            if heading:
                number += 1
                entries.append((f"text{n:04d}.xhtml#h{number}", esc(" ".join(plain(text).split()))))
            body.append(f'<h2 id="h{number}">{lines}</h2>' if heading else f"<p>{lines}</p>")
        files.append((f"text{n:04d}.xhtml", page(title, "\n".join(body)), esc(blocks[0][0])))
    if not entries:  # no headings: the pages are the contents
        entries = [(f, name) for f, _, name in files] if book.new_pages else [(files[0][0], title)]
    contents = "".join(f'<li><a href="{f}">{name}</a></li>' for f, name in entries)
    nav = page(title, f'<nav epub:type="toc" id="toc"><h1>{title}</h1><ol>{contents}</ol></nav>',
               ' xmlns:epub="http://www.idpf.org/2007/ops"')
    book_id = f"urn:uuid:{uuid.uuid4()}"
    ncx = (f'<?xml version="1.0" encoding="UTF-8"?>\n<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1"><head>'
           f'<meta name="dtb:uid" content="{book_id}"/></head><docTitle><text>{title}</text></docTitle><navMap>'
           + "".join(f'<navPoint id="n{i}" playOrder="{i}"><navLabel><text>{name}</text></navLabel><content src="{f}"/></navPoint>'
                     for i, (f, name) in enumerate(entries, 1)) + "</navMap></ncx>")
    creator = f"<dc:creator>{esc(book.author)}</dc:creator>" if book.author else ""
    creator += f"<dc:date>{book.year.zfill(4)}</dc:date>" if book.year else ""
    items = refs = ""
    if book.cover:
        files.insert(0, ("cover.xhtml", page(title, f'<div class="cover"><img src="cover.jpg" alt="{title}"/></div>'), ""))
        creator += '<meta name="cover" content="cover"/>'  # older readers look here, newer ones at the properties below
        items = '<item id="cover" href="cover.jpg" media-type="image/jpeg" properties="cover-image"/>'
    opf = (f'<?xml version="1.0" encoding="UTF-8"?>\n<package xmlns="http://www.idpf.org/2007/opf" version="3.0" '
           f'unique-identifier="id" xml:lang="{book.language}"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
           f'<dc:identifier id="id">{book_id}</dc:identifier><dc:title>{title}</dc:title><dc:language>{book.language}</dc:language>'
           f'{creator}<meta property="dcterms:modified">{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}</meta></metadata><manifest>'
           '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
           '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
           '<item id="css" href="style.css" media-type="text/css"/><item id="font" href="font.ttf" media-type="font/ttf"/>'
           + items + "".join(f'<item id="t{i}" href="{f}" media-type="application/xhtml+xml"/>' for i, (f, *_) in enumerate(files))
           + '</manifest><spine toc="ncx">' + "".join(f'<itemref idref="t{i}"/>' for i in range(len(files))) + "</spine></package>")
    css = (f'@font-face {{ font-family: "{FAMILY}"; src: url(font.ttf); }}\n'
           f'body {{ font-family: "{FAMILY}", "Padauk", serif; line-height: 1.8; }}\np {{ margin: 0 0 0.8em; }}\n'
           "h1, h2 { font-size: 1.3em; font-weight: normal; line-height: 1.7; margin: 1.2em 0 0.6em; page-break-after: avoid; }\n"
           ".cover { text-align: center; }\n.cover img { max-width: 100%; max-height: 98vh; }\n"
           "table { border-collapse: collapse; margin: 0 0 0.8em; }\ntd { border: 1px solid #888; padding: 0.1em 0.4em; vertical-align: top; }\n")
    container = ('<?xml version="1.0" encoding="UTF-8"?>\n<container version="1.0" '
                 'xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="OEBPS/content.opf" '
                 'media-type="application/oebps-package+xml"/></rootfiles></container>')
    return packed([("META-INF/container.xml", container), ("OEBPS/content.opf", opf), ("OEBPS/nav.xhtml", nav),
                   ("OEBPS/toc.ncx", ncx), ("OEBPS/style.css", css), ("OEBPS/font.ttf", FONT.read_bytes()),
                   *([("OEBPS/cover.jpg", book.cover)] if book.cover else []),
                   *((f"OEBPS/{f}", data) for f, data, _ in files)], ("mimetype", "application/epub+zip"))


# --------------------------------------------------------------------------- PDF

A4 = (595.28, 841.89)
MARGIN = 62.0
SIZE, HEADING_SIZE = 12.0, 16.0
LEADING = 1.95  # Mon letters have signs above and stacked letters below
PAD = 4.0  # white around the text in a cell of a table
CLOSING = "၊။,.!?:;)]}”’\"'"
OPENING = "([{“‘"
BOLD, SLANT = 0.035, 0.2  # the fonts have no bold and italic Mon letters: a line around each letter, and leaning letters


class Face:
    """One font: shapes text with HarfBuzz, and remembers which glyphs are needed."""

    def __init__(self, path, name: str):
        import uharfbuzz as hb
        from fontTools.ttLib import TTFont
        self.hb, self.path, self.name = hb, path, name
        self.tt = TTFont(path)
        self.letters = self.tt.getBestCmap()
        self.font = hb.Font(hb.Face(path.read_bytes()))
        self.em = self.tt["head"].unitsPerEm
        self.advance = [w for w, _ in (self.tt["hmtx"][g] for g in self.tt.getGlyphOrder())]
        self.used: dict[int, str] = {0: ""}

    @lru_cache(maxsize=50000)
    def shape(self, text: str) -> list[tuple[int, int, int, int]]:
        """[(glyph, advance, x offset, y offset)] in font units."""
        buffer = self.hb.Buffer()
        buffer.add_str(text)
        buffer.guess_segment_properties()
        if any("\u1000" <= c <= "\u109f" for c in text):
            buffer.script = "Mymr"
        self.hb.shape(self.font, buffer)
        starts = sorted({i.cluster for i in buffer.glyph_infos}) + [len(text)]
        for i in buffer.glyph_infos:
            self.used.setdefault(i.codepoint, text[i.cluster:starts[starts.index(i.cluster) + 1]])
        return [(i.codepoint, p.x_advance, p.x_offset, p.y_offset) for i, p in zip(buffer.glyph_infos, buffer.glyph_positions)]


class Pdf:
    def __init__(self, book: Book):
        self.book = book
        self.faces = [Face(FONT, "F1"), Face(SPARE_FONT, "F2")]
        self.missing: set[str] = set()
        self.pages: list[list[str]] = []
        self.outline: list[tuple[str, int, float]] = []
        self.y = 0.0

    def runs(self, text: str) -> list[tuple[Face, str]]:
        """Pieces with one font and one script each: HarfBuzz stacks letters only when it is told that they are Myanmar."""
        out = []
        script = None
        for c in text:
            mine = "Mymr" if "\u1000" <= c <= "\u109f" else "Latn" if c.isalpha() else script
            face = next((f for f in self.faces if ord(c) in f.letters), None)
            if face is None:
                self.missing.add(c)
                face, c = self.faces[0], "?"
            if out and out[-1][0] is face and script in (mine, None):
                out[-1][1] += c
            else:
                out.append([face, c])
            script = mine
        return out

    def width(self, text: str, size: float) -> float:
        return sum(a * size / face.em for face, t in self.runs(text) for _, a, *_ in face.shape(t))

    def lines(self, text: str, size: float, room: float) -> list[str]:
        """Break one line of text. At a space if there is one near the end, else between syllables."""
        parts: list[str] = []
        for part in re.findall(r" +|[^ ]+", text):
            for s in ([part] if part[0] == " " else syllables(part)):
                if parts and parts[-1][0] != " " and s[0] != " " and (s[0] in CLOSING or parts[-1][-1] in OPENING):
                    parts[-1] += s
                elif s[0] != " " and self.width(s, size) > room:  # a very long English word
                    parts += list(s)
                else:
                    parts.append(s)
        out, line, used = [], [], 0.0
        for s in parts:
            w = self.width(s, size)
            if line and s[0] != " " and used + w > room:
                keep = len(line)
                space = max((i for i, p in enumerate(line) if p[0] == " "), default=0)
                if space and sum(self.width(p, size) for p in line[:space]) > room * 0.8:
                    keep = space
                out.append("".join(line[:keep]).strip())
                line = [p for i, p in enumerate(line[keep:]) if i or p[0] != " "]
                used = sum(self.width(p, size) for p in line)
            line.append(s)
            used += w
        return out + ["".join(line).strip()]

    def styled_lines(self, text: str, size: float, room: float) -> list[list[tuple[bool, bool, str]]]:
        """The lines of a paragraph, as pieces that are bold or italic."""
        letters, whole, out, at = [p[:2] for p in styled(clean(text)) for _ in p[2]], plain(clean(text)), [], 0
        for line in (l for part in whole.split("\n") for l in self.lines(part, size, room)):
            at = whole.index(line, at)
            out.append([])
            for look, group in groupby(range(at, at + len(line)), key=letters.__getitem__):
                group = list(group)
                out[-1].append((*look, whole[group[0]:group[-1] + 1]))
            at += len(line)
        return out

    def new_page(self):
        self.pages.append([])
        self.y = A4[1] - MARGIN

    def draw(self, line: list[tuple[bool, bool, str]], x: float, y: float, size: float):
        actual = ("\ufeff" + "".join(t for *_, t in line)).encode("utf-16-be").hex()  # copying and searching give the real letters, in order
        out = [f"/Span <</ActualText <{actual}>>> BDC BT"]
        for bold, italic, face, t in ((b, i, *run) for b, i, piece in line for run in self.runs(piece)):
            out.append(f"/{face.name} {size:g} Tf 1 0 {SLANT if italic else 0:g} 1 {x:.2f} {y:.2f} Tm")
            if bold:
                out.append(f"2 Tr {BOLD * size:.2f} w 0 G")
            pen = at = rise = 0
            array: list[str] = []
            for glyph, advance, dx, dy in face.shape(t):
                if dy != rise:
                    if array:
                        out.append(f"[{''.join(array)}] TJ")
                        array = []
                    out.append(f"{dy * size / face.em:.2f} Ts")
                    rise = dy
                if shift := pen + dx - at:
                    array.append(f"{-shift * 1000 / face.em:.0f}")
                array.append(f"<{glyph:04x}>")
                at = pen + dx + face.advance[glyph]
                pen += advance
            out.append(f"[{''.join(array)}] TJ" + (" 0 Ts" if rise else "") + (" 0 Tr" if bold else ""))
            x += pen * size / face.em
        self.pages[-1].append("\n".join(out) + "\nET EMC")

    def columns(self, rows: list[list[str]], room: float) -> list[float]:
        """Width of each column: narrow ones get what they need, and the wide ones share the rest."""
        need = [max(self.width(plain(clean(r[i])), SIZE) for r in rows) + 2 * PAD + 1 for i in range(len(rows[0]))]
        out, wide = [0.0] * len(need), set(range(len(need)))
        while wide:
            share = (room - sum(out)) / len(wide)
            narrow = {i for i in wide if need[i] <= share}
            for i in narrow or wide:
                out[i] = min(need[i], share)
            wide = wide - narrow if narrow else set()
        return out

    def table(self, rows: list[list[str]], room: float):
        """A table with lines around the cells. A row stays on one page when it fits there."""
        widths, step = self.columns(rows, room), SIZE * LEADING
        most = int((A4[1] - 2 * MARGIN - 2 * PAD) // step)
        for r in rows:
            cells = [self.styled_lines(c, SIZE, w - 2 * PAD) for c, w in zip(r, widths)]
            for at in range(0, max(map(len, cells)), most):
                part = [c[at:at + most] for c in cells]
                high = step * max(map(len, part)) + 2 * PAD
                if self.y - high < MARGIN:
                    self.new_page()
                x = MARGIN
                for lines, w in zip(part, widths):
                    self.pages[-1].append(f"0.5 w 0.5 G {x:.2f} {self.y - high:.2f} {w:.2f} {high:.2f} re S")
                    for i, line in enumerate(lines):
                        self.draw(line, x + PAD, self.y - PAD - i * step - SIZE * 1.25, SIZE)
                    x += w
                self.y -= high
        self.y -= 14

    def write(self) -> bytes:
        room = A4[0] - 2 * MARGIN
        for n, (_, blocks) in enumerate(self.book.full_pages()):
            if not self.pages or self.book.new_pages and n:
                self.new_page()
            for heading, text in blocks:
                if rows := table_rows(text):
                    self.table(rows, room)
                    continue
                size = HEADING_SIZE if heading else SIZE
                lines = self.styled_lines(text, size, room)
                step, top = size * LEADING, self.y > A4[1] - MARGIN - 1
                if heading:
                    self.y -= 0 if top else 8
                    if self.y - step * len(lines) - 2 * SIZE * LEADING < MARGIN and not top:
                        self.new_page()
                for i, line in enumerate(lines):
                    if self.y - step < MARGIN:
                        self.new_page()
                    if heading and not i:
                        self.outline.append((" ".join(plain(text).split()), len(self.pages) - 1, self.y))
                    self.draw(line, MARGIN, self.y - size * 1.25, size)
                    self.y -= step
                self.y -= 7
        if not self.pages:
            self.new_page()
        count = len(self.pages)
        for i in range(count):
            self.pages.append(self.pages.pop(0))  # draw() writes on the last page
            self.draw([(False, False, str(i + 1))], A4[0] / 2 - self.width(str(i + 1), 9) / 2, 32, 9)
        return self.file()

    def file(self) -> bytes:
        objects: list[bytes] = []

        def add(data: str | bytes, stream: bytes | None = None) -> int:
            data = data.encode() if isinstance(data, str) else data
            if stream is not None:
                stream = zlib.compress(stream)
                data = data[:-2] + b" /Filter /FlateDecode /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream"
            objects.append(data)
            return len(objects)

        text = lambda t: f"<{(chr(0xfeff) + clean(t)).encode('utf-16-be').hex()}>"
        catalog, tree = add(""), add("")
        fonts = " ".join(f"/{f.name} {self.embed(f, add)} 0 R" for f in self.faces if len(f.used) > 1)
        kids = []
        for page in self.pages:
            content = add("<< >>", "\n".join(page).encode())
            kids.append(add(f"<< /Type /Page /Parent {tree} 0 R /MediaBox [0 0 {A4[0]} {A4[1]}] /Contents {content} 0 R "
                            f"/Resources << /Font << {fonts} >> >> >>"))
        sheets = [self.cover(add, tree), *kids] if self.book.cover else kids
        objects[tree - 1] = f"<< /Type /Pages /Count {len(sheets)} /Kids [{' '.join(f'{k} 0 R' for k in sheets)}] >>".encode()
        marks = ""
        if self.outline:
            root, first = add(""), len(objects) + 1
            last = first + len(self.outline) - 1
            for i, (name, page, y) in enumerate(self.outline, first):
                near = (f" /Prev {i - 1} 0 R" if i > first else "") + (f" /Next {i + 1} 0 R" if i < last else "")
                add(f"<< /Title {text(name)} /Parent {root} 0 R /Dest [{kids[page]} 0 R /XYZ 0 {y:.0f} 0]{near} >>")
            objects[root - 1] = f"<< /Type /Outlines /First {first} 0 R /Last {last} 0 R /Count {len(self.outline)} >>".encode()
            marks = f" /Outlines {root} 0 R"
        objects[catalog - 1] = (f"<< /Type /Catalog /Pages {tree} 0 R /Lang ({self.book.language}){marks} "
                                f"/Metadata {self.about(objects)} 0 R "
                                "/ViewerPreferences << /DisplayDocTitle true >> >>").encode()
        author = f" /Author {text(self.book.author)}" if self.book.author else ""
        year = f" /Year ({self.book.year})" if self.book.year else ""
        info = add(f"<< /Title {text(self.book.title)}{author}{year} /Producer (Mon OCR) >>")
        out, places = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n"), []
        for i, data in enumerate(objects, 1):
            places.append(len(out))
            out += b"%d 0 obj\n" % i + data + b"\nendobj\n"
        start = len(out)
        out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1) + b"".join(b"%010d 00000 n \n" % p for p in places)
        out += b"trailer\n<< /Size %d /Root %d 0 R /Info %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, catalog, info, start)
        return bytes(out)

    def cover(self, add, tree: int) -> int:
        """A page with only the picture, in the middle and as large as the sheet allows. It has no page number."""
        wide, high = fitted(self.book.cover, *A4)
        with Image.open(io.BytesIO(self.book.cover)) as im:
            size, colors = im.size, "DeviceGray" if im.mode == "L" else "DeviceRGB"
        # A JPEG goes into the file as it is.
        picture = add(f"<< /Type /XObject /Subtype /Image /Width {size[0]} /Height {size[1]} /ColorSpace /{colors} "
                      f"/BitsPerComponent 8 /Filter /DCTDecode /Length {len(self.book.cover)} >>\nstream\n".encode()
                      + self.book.cover + b"\nendstream")
        content = add("<< >>", f"q {wide:.2f} 0 0 {high:.2f} {(A4[0] - wide) / 2:.2f} {(A4[1] - high) / 2:.2f} cm /Cover Do Q".encode())
        return add(f"<< /Type /Page /Parent {tree} 0 R /MediaBox [0 0 {A4[0]} {A4[1]}] /Contents {content} 0 R "
                   f"/Resources << /XObject << /Cover {picture} 0 R >> >> >>")

    def about(self, objects: list[bytes]) -> int:
        """Title, author, language and year for library programs (XMP). Not compressed, so that they can find it."""
        book, esc = self.book, lambda t: html.escape(clean(t))
        each = lambda name, kind, value: f"<dc:{name}><rdf:{kind}><rdf:li>{value}</rdf:li></rdf:{kind}></dc:{name}>" if value else ""
        title = f'<dc:title><rdf:Alt><rdf:li xml:lang="x-default">{esc(book.title)}</rdf:li></rdf:Alt></dc:title>'
        xmp = ('<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?><x:xmpmeta xmlns:x="adobe:ns:meta/">'
               '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" '
               f'xmlns:dc="http://purl.org/dc/elements/1.1/">{title}{each("creator", "Seq", esc(book.author))}'
               f'{each("language", "Bag", book.language)}{each("date", "Seq", book.year and book.year.zfill(4))}'
               '</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>').encode()
        objects.append(b"<< /Type /Metadata /Subtype /XML /Length %d >>\nstream\n" % len(xmp) + xmp + b"\nendstream")
        return len(objects)

    def embed(self, face: Face, add) -> int:
        """The glyphs that are used, under their own numbers."""
        from fontTools import subset
        from fontTools.ttLib import TTFont
        used = sorted(face.used)
        small = TTFont(face.path)
        options = subset.Options(retain_gids=True, notdef_outline=True, layout_features=[], hinting=False)
        options.drop_tables += ["GSUB", "GPOS", "GDEF", "Silf", "Glat", "Gloc", "Feat", "Sill"]
        cutter = subset.Subsetter(options)
        cutter.populate(gids=used)
        cutter.subset(small)
        data = io.BytesIO()
        small.save(data)
        k = 1000 / face.em
        head, across = face.tt["head"], face.tt["hhea"]
        name = f"MONOCR+{face.tt['name'].getDebugName(6)}"
        file = add(f"<< /Length1 {len(data.getvalue())} >>", data.getvalue())
        about = add(f"<< /Type /FontDescriptor /FontName /{name} /Flags 4 /ItalicAngle 0 /StemV 80 /CapHeight 700 "
                    f"/FontBBox [{head.xMin * k:.0f} {head.yMin * k:.0f} {head.xMax * k:.0f} {head.yMax * k:.0f}] "
                    f"/Ascent {across.ascent * k:.0f} /Descent {across.descent * k:.0f} /FontFile2 {file} 0 R >>")
        widths = " ".join(f"{g} [{face.advance[g] * k:.2f}]" for g in used)
        inner = add(f"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /{name} /CIDSystemInfo << /Registry (Adobe) "
                    f"/Ordering (Identity) /Supplement 0 >> /FontDescriptor {about} 0 R /W [{widths}] /CIDToGIDMap /Identity >>")
        named = [(g, t) for g, t in sorted(face.used.items()) if t]
        table = ["/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /Mon def /CMapType 2 def",
                 "1 begincodespacerange <0000> <ffff> endcodespacerange"]
        for i in range(0, len(named), 100):
            part = named[i:i + 100]
            table += [f"{len(part)} beginbfchar", *(f"<{g:04x}> <{t.encode('utf-16-be').hex()}>" for g, t in part), "endbfchar"]
        letters = add("<< >>", "\n".join([*table, "endcmap end end"]).encode())
        return add(f"<< /Type /Font /Subtype /Type0 /BaseFont /{name} /Encoding /Identity-H /DescendantFonts [{inner} 0 R] "
                   f"/ToUnicode {letters} 0 R >>")


def to_pdf(book: Book) -> tuple[bytes, str]:
    """The file, and the characters that no font has: a "?" stands in their place."""
    pdf = Pdf(book)
    return pdf.write(), "".join(sorted(pdf.missing))


FORMATS = {
    "txt": ("text/plain; charset=utf-8", lambda b: (to_txt(b), "")),
    "docx": ("application/vnd.openxmlformats-officedocument.wordprocessingml.document", lambda b: (to_docx(b), "")),
    "epub": ("application/epub+zip", lambda b: (to_epub(b), "")),
    "pdf": ("application/pdf", to_pdf),
}


def write(book: Book, kind: str) -> tuple[bytes, str]:
    return FORMATS[kind][1](book)
