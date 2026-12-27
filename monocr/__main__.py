"""Command line: ./mon <command>"""

from __future__ import annotations

import argparse
import sys

from . import config


def main():
    try:
        run()
    except RuntimeError as e:
        if "out of memory" not in str(e).lower():
            raise
        sys.exit("❌ Out of GPU memory: close other apps. If you were reading a full page, crop it to one paragraph or line")


def run():
    ap = argparse.ArgumentParser(prog="./mon", description="Mon OCR: fine-tune Surya OCR 2.5")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="command")
    stage = lambda p: p.add_argument("stage", choices=config.STAGES)

    sub.add_parser("status", help="what is done and what to do next")
    sub.add_parser("doctor", help="check the Mac, the libraries and the GPU results")
    sub.add_parser("text", help="clean the text, check the tokenizer and the fonts")
    stage(sub.add_parser("render", help="draw the text as images"))
    p = sub.add_parser("bench", help="find the fastest settings on this Mac and estimate the time")
    p.add_argument("stage", choices=[s for s in config.STAGES if s not in config.PAGE_STAGES])
    p = sub.add_parser("train", help="train (run the same command again to continue after a stop)")
    stage(p)
    p.add_argument("--restart", action="store_true", help="start over (the old run is renamed and kept)")
    p.add_argument("--max-steps", type=int, default=0, help="stop at this step (for a trial)")
    p = sub.add_parser("eval", help="measure CER and show the errors on an HTML page")
    p.add_argument("data", choices=[*config.STAGES, "real", "pages", "feedback"],
                   help="real: input/real, pages: input/pages/test, feedback: corrected pages kept for testing")
    p.add_argument("--with", dest="model", choices=["base", *config.STAGES], default=None,
                   help="which model (base = original Surya)")
    p.add_argument("--max", type=int, default=0, help="how many images to test")
    p = sub.add_parser("ocr", help="read cropped images of one line or one paragraph")
    p.add_argument("images", nargs="+")
    p.add_argument("--with", dest="model", choices=["base", *config.STAGES], default=None)
    p = sub.add_parser("page", help="read whole pages (one or more columns) into .txt files")
    p.add_argument("images", nargs="+")
    p.add_argument("--with", dest="model", choices=["base", *config.STAGES], default=None)
    p.add_argument("--out", default="output", help="folder for the text files (default: output)")
    p = sub.add_parser("pdf", help="read a book (.pdf) page by page, without headers, footers and page numbers")
    p.add_argument("pdf")
    p.add_argument("--pages", default="", help="for example 1-30 or 1-30,45 (default: all)")
    p.add_argument("--with", dest="model", choices=["base", *config.STAGES], default=None)
    p.add_argument("--out", default="output/books", help="folder for the text (default: output/books)")
    p.add_argument("--again", action="store_true", help="read pages again that were read before")
    p.add_argument("--keep-margins", action="store_true", help="read headers, footers and page numbers too")
    p = sub.add_parser("blocks", help="find the paragraphs in the page images, to show them in ./mon feedback")
    p.add_argument("--with", dest="model", choices=config.PAGE_STAGES, default=None)
    p.add_argument("--out", default="output", help="folder with the text files of the pages (default: output)")
    p = sub.add_parser("feedback", help="correct what was read, next to the page image, and keep it for training")
    p.add_argument("--out", default="output", help="folder with the text files to check (default: output)")
    p.add_argument("--report", action="store_true", help="only print what was collected and the most frequent errors")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-open", action="store_true", help="do not open the browser")
    p = sub.add_parser("app", help="read, correct and export documents in the browser (PDF, PNG, JPEG)")
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--no-open", action="store_true", help="do not open the browser")
    stage(sub.add_parser("merge", help="merge the LoRA adapter into a full model"))
    a = ap.parse_args()
    cfg = config.load()

    if a.cmd == "status":
        from . import status
        status.main()
    elif a.cmd == "doctor":
        from . import doctor
        doctor.main(cfg)
    elif a.cmd == "text":
        from . import prepare
        prepare.main(cfg)
    elif a.cmd == "render":
        if a.stage in config.PAGE_STAGES:
            from . import render_page
            render_page.main(cfg) if a.stage == "page" else render_page.final(cfg)
        else:
            from . import render
            render.main(cfg, a.stage)
    elif a.cmd == "bench":
        from . import bench
        bench.main(cfg, a.stage)
    elif a.cmd == "train":
        from . import train
        train.main(cfg, a.stage, a.restart, a.max_steps)
    elif a.cmd == "eval":
        from . import evaluate
        evaluate.main(cfg, a.data, a.model, a.max)
    elif a.cmd == "ocr":
        from . import evaluate
        evaluate.ocr(cfg, a.images, a.model)
    elif a.cmd == "page":
        from . import read_page
        read_page.main(cfg, a.images, a.out, a.model)
    elif a.cmd == "pdf":
        from pathlib import Path
        from . import read_pdf
        read_pdf.main(cfg, Path(a.pdf), a.pages, a.out, a.model, a.again, a.keep_margins)
    elif a.cmd == "blocks":
        from pathlib import Path
        from . import blocks, feedback
        pages = feedback.Store(Path(a.out).resolve()).pages.values()
        blocks.main(cfg, [p["image_path"] for p in sorted(pages, key=lambda p: p["name"])], a.model)
    elif a.cmd == "feedback":
        from . import feedback
        feedback.report() if a.report else feedback.main(a.out, a.port, not a.no_open)
    elif a.cmd == "app":
        from . import app
        app.main(cfg, a.port, not a.no_open)
    elif a.cmd == "merge":
        from . import evaluate
        evaluate.merge(cfg, a.stage)


if __name__ == "__main__":
    main()
