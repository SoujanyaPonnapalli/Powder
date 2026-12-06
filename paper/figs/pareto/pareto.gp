# Powder Pareto frontier, styled after the LazyLog paper (SOSP '24): gnuplot EPS, Times New Roman, boxed axes with
# inward tics, no grid, borderless in-plot key, thick lines in gnuplot's named colours. One EPS per panel; the paper
# includes the .eps and pdflatex converts it (epstopdf), exactly as LazyLog's figures were made.
#
#   cd paper/figs/pareto && gnuplot pareto.gp      # -> pareto-rho0.eps, pareto-rho1.eps, pareto-key.eps
#   data: python scripts/figs/export_pareto_gnuplot.py outputs/figs/pareto-product/machines all-up

purple = "#8060C0"   # LazyLog's series colours (mediumpurple3, orange, olive, dark green)
orange = "#FFA500"
olive  = "#808000"
green  = "#006400"
grey   = "#7F7F7F"

set terminal postscript eps enhanced color solid font "Times-New-Roman,24" size 3.3,2.5
set border 15 lw 2
set tics scale 1.2 nomirror front
set xtics nomirror out offset 0,0.3
set ytics nomirror out offset 0.5,0
set xtics border in mirror
set ytics border in mirror
set xlabel "Cluster cost (\$/h)" offset 0,0.9
set ylabel "All RSMs up (nines)" offset 2.0,0
set lmargin 7.2
set rmargin 1.5
set tmargin 0.8
set bmargin 3.2
set xrange [0:32]
set xtics 0,5,30
set yrange [2.3:4.95]
set ytics 2.5,0.5,4.5
unset mytics
set pointsize 1.6
set style arrow 1 head filled size screen 0.016,18 lw 2.5 lc rgb grey

set style line 1 lw 7 lc rgb purple dt 1                        # Powder frontier (step line)
set style line 2 lw 4 lc rgb purple pt 7 ps 2.1                 # Powder: max availability at baseline cost
set style line 3 lw 4 lc rgb orange pt 5 ps 1.9                 # Powder: min cost at baseline availability
set style line 4 lw 4 lc rgb "black" pt 6 ps 2.3                # random placement
set style line 5 lw 4 lc rgb green pt 4 ps 2.2                  # min cost placement

do for [price in "rho0 rho1"] {
    set output sprintf("pareto-%s.eps", price)
    d(name) = sprintf("data/%s-%s.dat", price, name)
    unset key
    plot d("arrows") using 1:2:($3-$1):($4-$2) with vectors arrowstyle 1 notitle, \
         d("frontier") using 1:2 with lines ls 1 title "Powder frontier", \
         d("max") using 1:2:3:4 with yerrorbars ls 2 notitle, \
         d("max") using 1:2 with points ls 2 title "Powder, at baseline cost", \
         d("min") using 1:2:3:4 with yerrorbars ls 3 notitle, \
         d("min") using 1:2 with points ls 3 title "Powder, at baseline avail.", \
         d("blind") using 1:2 with points ls 4 title "Random placement", \
         d("blind") using 1:2:3 with labels offset 0,-1.15 center font ",21" notitle, \
         d("cheap") using 1:2 with points ls 5 title "Min cost placement", \
         d("cheap") using 1:2:3 with labels offset 1.0,-0.1 left font ",21" tc rgb green notitle
}

# Shared key above both panels (LazyLog puts its keys above the plot area). Laid out by hand: gnuplot's automatic
# key layout depends on the (empty) plot area. Included at \columnwidth it has the panels' 0.5 scale.
set output "pareto-key.eps"
set terminal postscript eps enhanced color solid font "Times-New-Roman,24" size 6.6,0.62
unset border; unset tics; unset xlabel; unset ylabel; unset key; unset label; unset arrow
set lmargin at screen 0; set rmargin at screen 1; set tmargin at screen 1; set bmargin at screen 0
set xrange [0:1]; set yrange [0:1]
y1 = 0.73; y2 = 0.25
set arrow from 0.020, y1 to 0.075, y1 nohead ls 1
set label "Powder frontier" at 0.085, y1 left
set label "Powder, at baseline cost" at 0.335, y1 left
set label "Powder, at baseline availability" at 0.665, y1 left
set label "Random placement" at 0.180, y2 left
set label "Min cost placement" at 0.555, y2 left
plot "+" using (0.31):(y1) every ::0::0 with points ls 2 notitle, \
     "+" using (0.64):(y1) every ::0::0 with points ls 3 notitle, \
     "+" using (0.155):(y2) every ::0::0 with points ls 4 notitle, \
     "+" using (0.53):(y2) every ::0::0 with points ls 5 notitle
