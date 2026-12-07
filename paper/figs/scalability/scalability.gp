# Powder scalability (rho0, capacity 500): optimizer VM cost per solve vs monthly savings over rf5-blind, in the
# paper's LazyLog style (paper/figs/lazylog.gp, paper/figs/STYLE.md).
#
#   python scripts/figs/export_scalability_gnuplot.py --price rho0 --vm-usd-per-h 8.568 <rows dirs...>  # -> data/
#   cd paper/figs/scalability && gnuplot scalability.gp   # -> scalability-rho0.eps, scalability-key.eps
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
