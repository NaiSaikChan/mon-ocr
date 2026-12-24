#!/bin/bash
# Run once. Everything is installed into .venv in this folder (except uv and fribidi, from Homebrew).
set -euo pipefail
cd "$(dirname "$0")"

if [ "$(uname -sm)" != "Darwin arm64" ]; then
  echo "❌ This script is for Apple Silicon Macs (M1 or newer). For Linux see README.md"; exit 1
fi
if ! command -v brew >/dev/null; then
  [ -x /opt/homebrew/bin/brew ] && eval "$(/opt/homebrew/bin/brew shellenv)"
fi
if ! command -v brew >/dev/null; then
  echo "❌ Homebrew is missing. Install it from https://brew.sh, then run this script again"; exit 1
fi

echo "▶️  1/3  uv (manages Python) and fribidi (shapes Mon text)"
command -v uv >/dev/null || brew install uv
brew list fribidi >/dev/null 2>&1 || brew install fribidi

echo "▶️  2/3  Python 3.12"
[ -x .venv/bin/python ] || uv venv --python 3.12 .venv

echo "▶️  3/3  Libraries (exact versions)"
uv pip install --python .venv/bin/python -r requirements.lock

chmod +x mon
echo
./mon doctor
