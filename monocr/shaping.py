"""Make sure Pillow really shapes Myanmar script.

Pillow's Mac wheel loads FriBiDi at run time and looks in /usr/local/lib only, not in Apple Silicon
Homebrew's /opt/homebrew/lib. Without it Pillow silently draws letters one after another, so stacked
letters come out wrong. The `mon` script adds the Homebrew folder; this check proves that it worked.
"""

from __future__ import annotations

import sys

from PIL import features


def shaping_ok() -> bool:
    return bool(features.check_feature("raqm")) and bool(features.check_feature("fribidi"))


def require_shaping():
    if not shaping_ok():
        sys.exit("❌ Pillow cannot shape stacked Mon letters (FriBiDi not found).\n"
                 "   On a Mac: `brew install fribidi`, then always use `./mon ...` (not python directly).\n"
                 "   On Linux: install libfribidi0.")
