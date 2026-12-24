"""Read cropped images of printed Mon text (one line or one paragraph per image).

    python mon_ocr.py line1.png line2.png
    python mon_ocr.py --model /path/to/surya-mon-ocr --json scans/*.png

The image resizing follows Surya (surya/inference/util.py, Apache-2.0).
"""

import argparse
import html
import json
import re

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

REPO = "saikchan/surya-mon-ocr"
PROMPT = "OCR this block image to HTML."  # the prompt used in training: do not change it
EOS_ID = 2  # <|im_end|>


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
    text = re.sub(r"<br\s*/?>|</p>\s*<p>", " ", text)
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", text)).split())


class MonOCR:
    def __init__(self, model=REPO, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available()
                                 else "mps" if torch.backends.mps.is_available() else "cpu")
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = AutoModelForImageTextToText.from_pretrained(model, dtype=dtype).to(self.device).eval()

    @torch.inference_mode()
    def read(self, image, max_new_tokens=700):
        """`image` is a path or a PIL image. Returns the text."""
        img = (image if isinstance(image, Image.Image) else Image.open(image)).convert("RGB")
        size = fitted_size(*img.size)
        if img.size != size:
            img = img.resize(size, Image.Resampling.LANCZOS)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(text=[prompt], images=[img], return_tensors="pt").to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=EOS_ID,
                                  pad_token_id=self.processor.tokenizer.pad_token_id)
        ids = out[0, inputs["input_ids"].shape[1]:].tolist()
        ids = ids[:ids.index(EOS_ID)] if EOS_ID in ids else ids
        return plain(self.processor.tokenizer.decode(ids, skip_special_tokens=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default=REPO, help="Hub repo or a local folder")
    ap.add_argument("--device", choices=["cuda", "mps", "cpu"])
    ap.add_argument("--json", action="store_true", help="one JSON object per line")
    args = ap.parse_args()
    ocr = MonOCR(args.model, args.device)
    for path in args.images:
        text = ocr.read(path)
        print(json.dumps({"image": path, "text": text}, ensure_ascii=False) if args.json else f"{path}\n{text}\n", flush=True)
