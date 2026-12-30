"""Read images of printed Mon text: whole pages, or crops of one line or one paragraph.

    python mon_ocr.py --page page1.png page2.jpg
    python mon_ocr.py line1.png line2.png
    python mon_ocr.py --model /path/to/surya-mon-ocr --json scans/*.png

The image resizing follows Surya (surya/inference/util.py, Apache-2.0).
"""

import argparse
import html
import json
import re
import sys

import torch
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor

REPO = "saikchan/surya-mon-ocr"
PROMPT = "OCR this block image to HTML."  # the prompt used in training: do not change it
EOS_ID = 2  # <|im_end|>
PAGE_PIXELS = 2_000_000  # small page images are enlarged to about this size, as in training
PAGE_MAX_UPSCALE = 2.6
PAGE_MAX_TOKENS = 4600


def fitted_size(width, height, max_size=(3072, 2048), min_size=(1792, 28), grid=28):
    ratio, pixels = width / height, width * height
    max_px, min_px = max_size[0] * max_size[1], min_size[0] * min_size[1]
    scale = (max_px / pixels) ** 0.5 if pixels > max_px else (min_px / pixels) ** 0.5 if pixels < min_px else 1.0
    w, h = max(1, round(width * scale / grid)), max(1, round(height * scale / grid))
    while w * h * grid * grid > max_px and (w > 1 or h > 1):
        if h == 1 or (w > 1 and abs((w - 1) / h - ratio) < abs(w / (h - 1) - ratio)):
            w -= 1
        else:
            h -= 1
    return w * grid, h * grid


def plain(text):
    text = re.sub(r"<br\s*/?>|</p>\s*<p>|</?t(?:able|r|d|h)\b[^>]*>", " ", text)
    return tidy(" ".join(html.unescape(re.sub(r"<[^>]+>", "", text)).split()))


def table(match):
    """A table in the model's answer as lines of text. The same as in monocr/text.py."""
    rows = [[" ".join(re.sub(r"<[^>]+>", " ", c).replace("|", "/").split()) for c in re.split(r"<t[dh][^>]*>", r)[1:]]
            for r in re.split(r"<tr[^>]*>", match[1])]
    rows = ["| " + " | ".join(r) + " |" for r in rows if any(r)]
    return "</p>" + "\n".join(rows) + "</p>" if rows else ""


def plain_page(text):
    """Like `plain`, but keeps line breaks and puts a blank line between paragraphs. Each row of a table is one line:
    `| cell | cell |`."""
    text = re.sub(r"<table[^>]*>(.*?)(?:</table>|$)", table, text, flags=re.S)
    text = re.sub(r"</(p|h\d|div|tr)>", "\n\n", re.sub(r"<br\s*/?>", "\n", text))
    text = html.unescape(re.sub(r"<[^>]+>", "", text))
    lines = (" ".join(line.split()) for line in text.splitlines())
    return tidy(re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip())


LETTER = r"[\u1000-\u103f\u104c-\u108f\u109a-\u109f]"  # Myanmar script without digits and punctuation
LATIN = r"[A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f]"


def tidy(text):
    """Spelling rules that do not depend on the picture. The same as in monocr/text.py."""
    # One order for marks that look the same in either order, and a plain hyphen.
    text = text.replace("\u1032\u102b", "\u102b\u1032").replace("\u1032\u102c", "\u102c\u1032").replace("\u2212", "-")
    # The asat comes last in a syllable with E and AA, and before the E when there is no AA.
    text = re.sub("\u1031([\u103b-\u103e\u105e-\u1060]+)", "\\1\u1031", text)
    text = re.sub("\u103a\u1031([\u102b\u102c])|\u1031\u103a([\u102b\u102c])", lambda m: "\u1031" + (m[1] or m[2]) + "\u103a", text)
    text = text.replace("\u1031\u103a", "\u103a\u1031")
    # A final NGA with a tone mark is Burmese: the Mon letter looks the same there but never has one.
    text = re.sub("\u105a(?=\u1037\u103a|\u103a[\u1037\u1038])", "\u1004", text)
    # One space between Mon or Burmese letters and a bracket or an English word that touches them.
    return re.sub(rf"(?<={LETTER})(?=\(|{LATIN})|(?<=\))(?={LETTER})|({LATIN}[0-9]*)(?={LETTER})",
                  lambda m: (m[1] or "") + " ", text)


class MonOCR:
    def __init__(self, model=REPO, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available()
                                 else "mps" if torch.backends.mps.is_available() else "cpu")
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = AutoModelForImageTextToText.from_pretrained(model, dtype=dtype).to(self.device).eval()

    @torch.inference_mode()
    def read(self, image, max_new_tokens=700):
        """Read one line or one paragraph. `image` is a path or a PIL image. Returns the text."""
        return plain(self._generate(self._open(image), max_new_tokens)[0])

    @torch.inference_mode()
    def read_page(self, image, max_new_tokens=PAGE_MAX_TOKENS):
        """Read a whole page, column by column. Returns the text with a blank line between paragraphs."""
        img = self._open(image)
        k = min(PAGE_MAX_UPSCALE, (PAGE_PIXELS / (img.width * img.height)) ** 0.5)
        if k > 1:
            img = img.resize((round(img.width * k), round(img.height * k)), Image.Resampling.LANCZOS)
        text, finished = self._generate(img, max_new_tokens)
        if not finished:
            print("warning: stopped at the length limit, so the text may be cut off or repeated", file=sys.stderr)
        return plain_page(text)

    @staticmethod
    def _open(image):
        img = image if isinstance(image, Image.Image) else Image.open(image)
        return ImageOps.exif_transpose(img).convert("RGB")  # phone photos can be stored sideways

    def _generate(self, img, max_new_tokens):
        """Returns the raw model output (HTML) and whether the model finished by itself."""
        size = fitted_size(*img.size)
        if img.size != size:
            img = img.resize(size, Image.Resampling.LANCZOS)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(text=[prompt], images=[img], return_tensors="pt").to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=EOS_ID,
                                  pad_token_id=self.processor.tokenizer.pad_token_id)
        ids = out[0, inputs["input_ids"].shape[1]:].tolist()
        finished = EOS_ID in ids
        ids = ids[:ids.index(EOS_ID)] if finished else ids
        return self.processor.tokenizer.decode(ids, skip_special_tokens=False), finished


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--page", action="store_true", help="the images are whole pages, not cropped lines or paragraphs")
    ap.add_argument("--model", default=REPO, help="Hub repo or a local folder")
    ap.add_argument("--device", choices=["cuda", "mps", "cpu"])
    ap.add_argument("--json", action="store_true", help="one JSON object per line")
    args = ap.parse_args()
    ocr = MonOCR(args.model, args.device)
    for path in args.images:
        text = ocr.read_page(path) if args.page else ocr.read(path)
        print(json.dumps({"image": path, "text": text}, ensure_ascii=False) if args.json else f"{path}\n{text}\n", flush=True)
