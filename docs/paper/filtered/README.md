# Filtered-search paper (Phase 12)

`main.tex` (IEEE conference format) and a built copy, `WarpIndex-filtered-search.pdf`.
Every measured number is a macro from `generated/numbers.tex`; figures and
tables are in `generated/`. Rebuild them from the campaign-10 results with

    python scripts/paper/make_figures_filtered.py

then build the PDF with `latexmk -pdf main.tex` (needs `IEEEtran.cls`).
Author names and affiliation are placeholders.
