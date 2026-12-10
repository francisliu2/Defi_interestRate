#!/usr/bin/env bash
# Build main + supplement (cross-referenced with xr-hyper). Bootstrap passes tolerate the
# chicken-and-egg undefined refs; the final latexmk passes must exit 0.
set -euo pipefail
cd "$(dirname "$0")/.."
for f in A3_fallback_main A3_fallback_supplement; do
  pdflatex -interaction=nonstopmode "$f.tex" > /dev/null || true
  bibtex "$f" > /dev/null || true
done
for f in A3_fallback_main A3_fallback_supplement; do pdflatex -interaction=nonstopmode "$f.tex" > /dev/null || true; done
for f in A3_fallback_main A3_fallback_supplement A3_fallback_main; do
  latexmk -pdf -g -interaction=nonstopmode -halt-on-error "$f.tex" > /dev/null
  echo "latexmk $f exit $?"
done
for f in A3_fallback_main A3_fallback_supplement; do
  echo "$f: $(pdfinfo $f.pdf | awk '/Pages/{print $2}') pp; undefined: $(grep -c -i 'undefined' $f.log || true); overfull: $(grep -c 'Overfull' $f.log || true)"
done
