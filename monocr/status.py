"""`./mon status`: what is done, and the next command."""

from __future__ import annotations

import json

from .config import FONTS_JSON, IMAGES, PAGE_STAGES, REPORTS, RUNS, STAGES, WORK, bench_file


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main():
    steps = [("doctor", "Mac checked", (WORK / "doctor.json").exists(), ""),
             ("text", "text, tokenizer, fonts", FONTS_JSON.exists(), "")]
    for s in STAGES:
        bench, last, base, tuned = (read(bench_file(s)), read(RUNS / s / "last" / "state.json"),
                                    read(REPORTS / f"{s}_base.json"), read(REPORTS / f"{s}_{s}.json"))
        best = read(RUNS / s / "best" / "state.json")
        log = RUNS / s / "log.jsonl"
        total = read(RUNS / s / "total.json")
        done = bool(last and total and last["step"] >= total)
        pages = s in PAGE_STAGES
        rows = [
            (f"render {s}", f"{s}: images", (IMAGES / s / ("train.jsonl" if pages else "preview.png")).exists(), ""),
            (f"bench {s}", f"{s}: speed test", bool(bench),
             f"batch {bench['choice']['batch']}, ~{bench['hours']:.1f} h" if bench else ""),
            (f"eval {s} --with base", f"{s}: CER of the original model", bool(base), f"CER {base['cer']:.2%}" if base else ""),
            (f"train {s}", f"{s}: training", done and log.exists(),
             (f"step {last['step']}/{total}" if last and total else "")
             + (f", best CER {best['cer']:.2%}" if best else "")),
            (f"eval {s}", f"{s}: CER after training", bool(tuned), f"CER {tuned['cer']:.2%}" if tuned else ""),
        ]
        # The page stages take their batch size from config.toml, and need no base result to start.
        steps += [r for r in rows if not (pages and (r[0].startswith("bench") or r[0].endswith("base")))]
    nxt = next((i for i, st in enumerate(steps) if not st[2]), None)
    for i, (cmd, name, ok, note) in enumerate(steps):
        print(f"{'✅' if ok else '👉' if i == nxt else '  '} ./mon {cmd:<28} {name}  {note}")
    print(f"\nNext step:  ./mon {steps[nxt][0]}" if nxt is not None
          else "\nAll done. To test on real images: ./mon eval real")
