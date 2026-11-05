#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p output/pdf
for tool in xelatex; do
  command -v "$tool" >/dev/null || { echo "Missing tool: $tool" >&2; exit 1; }
done
if [[ ! -f figures/cover.pdf ]]; then
  echo 'Generate figures first: .venv/bin/python scripts/make_figures.py' >&2
  exit 1
fi
# All chapters and bibliography are embedded in main.tex.
xelatex -interaction=nonstopmode -halt-on-error main.tex > output/xelatex-pass1.log
xelatex -interaction=nonstopmode -halt-on-error main.tex > output/xelatex-pass2.log
xelatex -interaction=nonstopmode -halt-on-error main.tex > output/xelatex-pass3.log
cp main.pdf output/pdf/3dgs-foundations.pdf
printf '%s\n' 'Built output/pdf/3dgs-foundations.pdf'
