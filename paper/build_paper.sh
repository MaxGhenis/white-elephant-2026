#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# 1. Render both self-contained HTML and pdflatex PDF (+ keep index.tex)
quarto render

# 2. Build a verified, standalone arXiv source bundle (index.tex + index.bbl + references.bib)
TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT
cp index.tex references.bib "$TMPDIR/"
(
  cd "$TMPDIR"
  pdflatex -interaction=nonstopmode index.tex >/dev/null
  bibtex index >/dev/null
  pdflatex -interaction=nonstopmode index.tex >/dev/null
  pdflatex -interaction=nonstopmode index.tex >/dev/null
  tar -czf arxiv_source.tar.gz index.tex index.bbl references.bib
)
cp "$TMPDIR/arxiv_source.tar.gz" out/arxiv_source.tar.gz
cp "$TMPDIR/index.bbl" out/index.bbl
cp index.tex out/index.tex

# 3. Sync rendered artifacts into web/paper/web/ for static Vercel hosting
mkdir -p ../web/paper/web
cp out/index.html ../web/paper/web/index.html
cp out/index.pdf ../web/paper/web/index.pdf
cp out/index.tex ../web/paper/web/index.tex
cp out/arxiv_source.tar.gz ../web/paper/web/arxiv_source.tar.gz

echo "Built Quarto HTML, PDF, and verified arXiv bundle:"
ls -lh ../web/paper/web/
