# Shared figure style for the paper: the look of the LazyLog paper's graphs (SOSP '24, gnuplot 5.2 EPS, Times New
# Roman). Every paper figure loads this first, then sets only its own data, ranges and labels:
#
#   load "../lazylog.gp"          # from paper/figs/<figure>/
#   set output "panel.eps"
#
# Sizing contract: panels are drawn at PANEL_W x PANEL_H inches and included at 0.495\columnwidth (half column, scale
# ~0.5), keys at KEY_W x KEY_H included at \columnwidth. Fonts and line widths below are chosen for that scale; keep it
# so every figure has the same text size. A full-column single panel: draw at 6.6 x 2.5 and include at \columnwidth.
# See paper/figs/STYLE.md.

PANEL_W = 3.3; PANEL_H = 2.5
KEY_W = 6.6; KEY_H = 0.62

# Series colours, in this order (LazyLog's: gnuplot mediumpurple3, orange, olive, dark green); grey for annotations.
purple = "#8060C0"; orange = "#FFA500"; olive = "#808000"; green = "#006400"; grey = "#7F7F7F"

set terminal postscript eps enhanced color solid font "Times-New-Roman,24" size PANEL_W,PANEL_H

# Closed box, inward tics on all four sides, no grid, no minor tics.
set border 15 lw 2
set tics scale 1.2 front
set xtics border in mirror offset 0,0.3
set ytics border in mirror offset 0.5,0
unset mxtics; unset mytics
unset grid
set xlabel offset 0,0.9
set ylabel offset 2.0,0
set lmargin 7.2; set rmargin 1.5; set tmargin 0.8; set bmargin 3.2
unset key                              # keys go in a separate key EPS above the panels (see STYLE.md)

# Line styles 1-4: the series colours with thick lines and filled markers; 11-14 the same with hollow markers
# (baselines / comparison systems). Annotation arrows: arrowstyle 1.
set style line 1  lw 7 lc rgb purple pt 7 ps 2.1
set style line 2  lw 7 lc rgb orange pt 5 ps 1.9
set style line 3  lw 7 lc rgb olive  pt 13 ps 2.1
set style line 4  lw 7 lc rgb green  pt 9 ps 2.1
set style line 11 lw 4 lc rgb "black" pt 6 ps 2.3
set style line 12 lw 4 lc rgb green  pt 4 ps 2.2
set style line 13 lw 4 lc rgb olive  pt 12 ps 2.2
set style line 14 lw 4 lc rgb purple pt 8 ps 2.2
set style arrow 1 head filled size screen 0.016,18 lw 2.5 lc rgb grey
set pointsize 1.6

# key_begin(): switch to the key canvas (call after `set output "<figure>-key.eps"`). Entries are then laid out by
# hand with `set label` + one point/line sample each, because gnuplot's automatic key needs a plot area.
key_begin = 'set terminal postscript eps enhanced color solid font "Times-New-Roman,24" size KEY_W,KEY_H; unset border; unset tics; unset xlabel; unset ylabel; unset key; unset label; unset arrow; set lmargin at screen 0; set rmargin at screen 1; set tmargin at screen 1; set bmargin at screen 0; set xrange [0:1]; set yrange [0:1]'
