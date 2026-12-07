# Paper figure style (LazyLog look)

User decision 2026-12-06: paper graphs follow the look of the LazyLog paper (Luo et al., SOSP '24; PDF at
https://dassl-uiuc.github.io/pdfs/papers/lazylog.pdf). Its graphs are gnuplot 5.2 EPS in Times New Roman, included
with `\includegraphics{x.eps}` and converted by pdflatex (hence its `*-eps-converted-to.pdf` files). Reference
figure: `paper/figs/pareto/` (gnuplot `pareto.gp`, LaTeX `pareto-figure.tex`, rendered `preview-crop.png`).
matplotlib figures (`scripts/figs/render.py`) are for internal plots only; anything going into the paper uses this.

## Look
- gnuplot, `postscript eps enhanced color`, Times New Roman, every figure starts with `load "../lazylog.gp"`.
- Closed box (`border 15`), inward tics mirrored on all four sides, no grid, no minor tics.
- Series colours in this order: purple `#8060C0`, orange `#FFA500`, olive `#808000`, dark green `#006400`; grey
  `#7F7F7F` for arrows and annotations. Thick lines (lw 7), filled markers for our system, hollow markers for
  baselines (line styles 1-4 and 11-14 in `lazylog.gp`).
- Keys sit **above** the panels as a separate `*-key.eps`, laid out by hand (`eval key_begin`, then `set label` +
  one sample per entry), spanning the column. No key boxes.
- Direct labels (e.g. RF3/RF5/RF7) next to points, in the point's colour, a little smaller than tick labels (",21").
- Panels: two half-column subfigures side by side (`0.495\columnwidth`), plain subcaptions
  (`\captionsetup[subfigure]{labelfont=normalfont,textfont=normalfont}`), one `\caption` with a bold lead-in
  sentence: `\textbf{Cost vs.\ availability.} ...`.

## Sizing contract (keeps text the same size in every figure)
- Half-column panel: drawn at 3.3 x 2.5 in (`PANEL_W`, `PANEL_H`), included at `0.495\columnwidth`.
- Key: drawn at 6.6 x 0.62 in (`KEY_W`, `KEY_H`), included at `\columnwidth`.
- Full-column single panel: draw at 6.6 x 2.5 in, include at `\columnwidth`.
- Do not change the font size or line widths per figure; change the drawing size only in these ratios.

## Files per figure (`paper/figs/<name>/`)
- `data/*.dat`: plain whitespace columns, written by an exporter in `scripts/figs/` from the committed results
  (e.g. `scripts/figs/export_pareto_gnuplot.py`). Never type numbers into the .gp file.
- `<name>.gp`: loads `../lazylog.gp`, sets ranges/labels, writes one EPS per panel plus `<name>-key.eps`.
- `<name>-figure.tex`: the `figure` environment; `\includegraphics` paths **without extension** so either the
  `.pdf` or the `.eps` works.
- `<name>-*.pdf`: `epstopdf` of each EPS, committed, for upload (Overleaf: upload the PDFs + the snippet under the
  same `figs/<name>/` path, `\input{figs/<name>/<name>-figure.tex}`).

## Build and check
```
python scripts/figs/export_<name>_gnuplot.py ...           # data
cd paper/figs/<name> && gnuplot <name>.gp && for f in *.eps; do epstopdf "$f"; done
cd ../.. && pdflatex preview.tex                             # acmart sigplan 10pt, the SOSP format
```
Then look at the rendered page (`pdftoppm -r 220 -png preview.pdf`) for label collisions and clipped labels
before calling it done. Tools: `gnuplot-nox`, `texlive-{latex-extra,publishers,fonts-extra,plain-generic,font-utils}`.
