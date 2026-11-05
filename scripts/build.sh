#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p output/pdf
for tool in xelatex bibtex; do
  command -v "$tool" >/dev/null || { echo "Missing tool: $tool" >&2; exit 1; }
done
if [[ ! -f figures/cover.pdf ]]; then
  echo 'Generate figures first: .venv/bin/python scripts/make_figures.py' >&2
  exit 1
fi
# Build in the source directory so \include chapter auxiliary paths are valid.
xelatex -interaction=nonstopmode -halt-on-error main.tex > output/xelatex-pass1.log
bibtex main > output/bibtex.log
xelatex -interaction=nonstopmode -halt-on-error main.tex > output/xelatex-pass2.log
xelatex -interaction=nonstopmode -halt-on-error main.tex > output/xelatex-pass3.log
cp main.pdf output/pdf/3dgs-foundations.pdf
printf '%s\n' 'Built output/pdf/3dgs-foundations.pdf'
