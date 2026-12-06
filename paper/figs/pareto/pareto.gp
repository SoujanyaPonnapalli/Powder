# Powder Pareto frontier in the paper's LazyLog style (paper/figs/lazylog.gp, paper/figs/STYLE.md).
#
#   python scripts/figs/export_pareto_gnuplot.py outputs/figs/pareto-product/machines all-up   # -> data/*.dat
#   cd paper/figs/pareto && gnuplot pareto.gp      # -> pareto-rho0.eps, pareto-rho1.eps, pareto-key.eps
#
# Then convert once for upload (Overleaf or any pdflatex): `for f in *.eps; do epstopdf $f; done`.

load "../lazylog.gp"

set xlabel "Cluster cost (\$/h)"
set ylabel "All RSMs up (nines)"
set xrange [0:32]
set xtics 0,5,30
set yrange [2.3:4.95]
set ytics 2.5,0.5,4.5

# frontier: purple line (ls 1, no marker); Powder at baseline cost: ls 1 points; at baseline availability: ls 2;
# random placement: ls 11 (hollow black circle); min cost placement: ls 12 (hollow green square).
do for [price in "rho0 rho1"] {
    set output sprintf("pareto-%s.eps", price)
    d(name) = sprintf("data/%s-%s.dat", price, name)
    plot d("arrows") using 1:2:($3-$1):($4-$2) with vectors arrowstyle 1 notitle, \
         d("frontier") using 1:2 with lines ls 1 notitle, \
         d("max") using 1:2:3:4 with yerrorbars ls 1 lw 4 notitle, \
         d("max") using 1:2 with points ls 1 notitle, \
         d("min") using 1:2:3:4 with yerrorbars ls 2 lw 4 notitle, \
         d("min") using 1:2 with points ls 2 notitle, \
         d("blind") using 1:2 with points ls 11 notitle, \
         d("blind") using 1:2:3 with labels offset 0,-1.15 center font ",21" notitle, \
         d("cheap") using 1:2 with points ls 12 notitle, \
         d("cheap") using 1:2:3 with labels offset 1.0,-0.1 left font ",21" tc rgb green notitle
}

# Shared key above both panels, laid out by hand (two rows).
set output "pareto-key.eps"
eval key_begin
y1 = 0.73; y2 = 0.25
set arrow from 0.020, y1 to 0.075, y1 nohead ls 1
set label "Powder frontier" at 0.085, y1 left
set label "Powder, at baseline cost" at 0.335, y1 left
set label "Powder, at baseline availability" at 0.665, y1 left
set label "Random placement" at 0.180, y2 left
set label "Min cost placement" at 0.555, y2 left
plot "+" using (0.31):(y1) every ::0::0 with points ls 1 notitle, \
     "+" using (0.64):(y1) every ::0::0 with points ls 2 notitle, \
     "+" using (0.155):(y2) every ::0::0 with points ls 11 notitle, \
     "+" using (0.53):(y2) every ::0::0 with points ls 12 notitle
