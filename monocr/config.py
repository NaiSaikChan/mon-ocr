"""Paths and settings (config.toml)."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "input"
WORK = ROOT / "work"
RUNS = ROOT / "runs"
CORPUS = WORK / "corpus"
IMAGES = WORK / "images"
REPORTS = WORK / "reports"
FONTS_JSON = WORK / "fonts.json"
STAGES = ("line", "paragraph", "page", "final")  # each one continues from the one before
PAGE_STAGES = ("page", "final")


def load() -> dict:
    with (ROOT / "config.toml").open("rb") as fh:
        return tomllib.load(fh)


def bench_file(stage: str) -> Path:
    return WORK / f"bench_{stage}.json"


def runtime(cfg: dict, stage: str) -> dict:
    """dtype, kernel and batch for a stage: config.toml if set there, else what `bench` measured."""
    f = bench_file("paragraph" if stage in PAGE_STAGES else stage)  # pages: batch is set in config.toml, not measured
    measured = json.loads(f.read_text())["choice"] if f.exists() else {}
    fallback = {"dtype": "float32", "kernel": "matmul", "batch": 4 if stage == "line" else 1}
    asked = {"dtype": cfg["model"]["dtype"], "kernel": cfg["model"]["kernel"], "batch": cfg[stage]["train"]["batch"]}
    return {k: v if v != "auto" else measured.get(k, fallback[k]) for k, v in asked.items()}


def write_json(path: Path, obj):
    """In one step, so that a stop in the middle leaves the old file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)
