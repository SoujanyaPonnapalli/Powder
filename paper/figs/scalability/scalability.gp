# Powder scalability (rho0, capacity 500): optimizer VM cost per solve vs monthly savings over rf5-blind, in the
# paper's LazyLog style (paper/figs/lazylog.gp, paper/figs/STYLE.md).
#
#   python scripts/figs/export_scalability_gnuplot.py --price rho0 --vm-usd-per-h 8.568 <rows dirs...>  # -> data/
#   cd paper/figs/scalability && gnuplot scalability.gp   # -> scalability-{rho0,rho0-ondemand,compare}.eps + keys
#   (on-demand data: export ... --name rho0-ondemand outputs/figs/scalability/rho0-ondemand/rows)
#   for f in *.eps; do epstopdf "$f"; done

load "../lazylog.gp"

set logscale xy
set xlabel "RSMs deployed"
set ylabel "US\$ per month"
set xrange [0.7:15000]
set yrange [0.02:30000]
set xtics ("1" 1, "10" 10, "10^2" 100, "10^3" 1000, "10^4" 10000)
set ytics ("0.1" 0.1, "1" 1, "10" 10, "10^2" 100, "10^3" 1000, "10^4" 10000)
set lmargin 9.0
set ylabel offset 0.8,0

# savings: purple (ls 1, filled circles); optimizer VM cost per monthly solve: orange (ls 2, filled squares)
set output "scalability-rho0.eps"
plot "data/rho0.dat" using 1:3 with linespoints ls 1 notitle, \
     "data/rho0.dat" using 1:2 with linespoints ls 2 notitle

set output "scalability-key.eps"
unset logscale
eval key_begin
y1 = 0.5
set arrow from 0.040, y1 to 0.110, y1 nohead ls 1
set label "Savings vs. rf5-blind (\$/month)" at 0.125, y1 left
set arrow from 0.540, y1 to 0.610, y1 nohead ls 2
set label "Optimizer VM cost (\$/solve)" at 0.625, y1 left
plot "+" using (0.075):(y1) every ::0::0 with points ls 1 notitle, \
     "+" using (0.575):(y1) every ::0::0 with points ls 2 notitle

# ---- On-demand only (catalogue tier ondemand; --name rho0-ondemand): same panel and key as above.
set terminal postscript eps enhanced color solid font "Times-New-Roman,24" size PANEL_W,PANEL_H
set border 15 lw 2; set tics; set xtics border in mirror offset 0,0.3; set ytics border in mirror offset 0.5,0
unset mxtics; unset mytics
set xlabel "RSMs deployed" offset 0,0.9; set ylabel "US\$ per month"; unset label; unset arrow
set lmargin 7.2; set rmargin 1.5; set tmargin 0.8; set bmargin 3.2
set lmargin 9.0; set ylabel offset 0.8,0
set xrange [0.7:15000]; set yrange [0.02:30000]
set xtics ("1" 1, "10" 10, "10^2" 100, "10^3" 1000, "10^4" 10000)
set ytics ("0.1" 0.1, "1" 1, "10" 10, "10^2" 100, "10^3" 1000, "10^4" 10000)
set logscale xy
set output "scalability-rho0-ondemand.eps"
plot "data/rho0-ondemand.dat" using 1:3 with linespoints ls 1 notitle, \
     "data/rho0-ondemand.dat" using 1:2 with linespoints ls 2 notitle

# ---- Spot allowed (solid, filled) vs on-demand only (dashed, hollow), one panel.
set style line 21 lw 4 dt 2 lc rgb purple pt 6 ps 2.1
set style line 22 lw 4 dt 2 lc rgb orange pt 4 ps 1.9
set output "scalability-compare.eps"
plot "data/rho0.dat"          using 1:3 with linespoints ls 1  notitle, \
     "data/rho0.dat"          using 1:2 with linespoints ls 2  notitle, \
     "data/rho0-ondemand.dat" using 1:3 with linespoints ls 21 notitle, \
     "data/rho0-ondemand.dat" using 1:2 with linespoints ls 22 notitle

set output "scalability-compare-key.eps"
unset logscale
eval key_begin
set terminal postscript eps enhanced color solid font "Times-New-Roman,24" size KEY_W,1.0
ya = 0.72; yb = 0.25
set arrow from 0.040, ya to 0.110, ya nohead ls 1
set label "Savings, spot allowed" at 0.125, ya left
set arrow from 0.540, ya to 0.610, ya nohead ls 2
set label "Optimizer cost, spot allowed" at 0.625, ya left
set arrow from 0.040, yb to 0.110, yb nohead ls 21
set label "Savings, on-demand only" at 0.125, yb left
set arrow from 0.540, yb to 0.610, yb nohead ls 22
set label "Optimizer cost, on-demand only" at 0.625, yb left
plot "+" using (0.075):(ya) every ::0::0 with points ls 1 notitle, \
     "+" using (0.575):(ya) every ::0::0 with points ls 2 notitle, \
     "+" using (0.075):(yb) every ::0::0 with points ls 21 notitle, \
     "+" using (0.575):(yb) every ::0::0 with points ls 22 notitle
