# Fig 11, sensitivity to fault-rate input error, in the paper's LazyLog style (paper/figs/lazylog.gp, STYLE.md).
#
#   python scripts/figs/export_sensitivity_gnuplot.py [--metric all-up|mean] outputs/figs/sensitivity-ondemand/sensitivity-joint-sla5.5.json \
#          [outputs/figs/sensitivity-ondemand-ext/sensitivity-joint-sla5.5.json]          # -> data/*.dat, params.gp
#   cd paper/figs/sensitivity && gnuplot sensitivity.gp && for f in *.eps; do epstopdf $f; done

load "../lazylog.gp"
load "data/params.gp"

set logscale x
set xrange [XMIN:XMAX]
set xlabel "Assumed / true fault rate"

# (a) availability: true (joint MC at 1x, 95% CI) in purple; what the operator expected (joint MC at the assumed rates)
# hollow black; target dashed grey; picks below the target shaded.
set output "sensitivity-avail.eps"
set ylabel YLABEL
set yrange [YMIN:YMAX]
set ytics YMIN,YTIC,YMAX
if (MISS_HI > 0) { set object 1 rect from XMIN, graph 0 to MISS_HI, graph 1 back fc rgb "#E8E8E8" fs solid noborder }
if (SHOW_TARGET) {
    set arrow 1 from XMIN, SLA to XMAX, SLA nohead lw 4 lc rgb grey dt 2 back
    set label 1 sprintf("Target %g", SLA) at XMIN*1.06, SLA + 0.04 left font ",21" tc rgb grey front
}
# multipliers with no deployment reaching the target (data/unreachable.dat): a grey "n/a" at the target line
plot "data/unreachable.dat" using 1:(SHOW_TARGET ? SLA - 0.09 : YMIN + 0.12):("n/a") with labels font ",21" tc rgb grey notitle, \
     "data/expected.dat" using 1:2 with linespoints ls 11 lw 3 dt 3 notitle, \
     "data/truth.dat" using 1:2:3:4 with yerrorbars ls 1 lw 4 notitle, \
     "data/truth.dat" using 1:2 with linespoints ls 1 notitle
unset object 1; unset arrow 1; unset label 1

# (b) cost of the chosen deployment
set output "sensitivity-cost.eps"
set ylabel "Cluster cost (\$/h)"
set yrange [0:25]
set ytics 0,5,25
plot "data/cost.dat" using 1:2 with linespoints ls 2 notitle

# Shared key above both panels.
set output "sensitivity-key.eps"
unset logscale x
eval key_begin
y1 = 0.5
set arrow from 0.020, y1 to 0.075, y1 nohead ls 1
set label "True availability (1x faults)" at 0.105, y1 left
set arrow from 0.440, y1 to 0.495, y1 nohead ls 11 lw 3 dt 3
set label "Expected (assumed faults)" at 0.525, y1 left
if (SHOW_TARGET) {
    set arrow from 0.805, y1 to 0.860, y1 nohead lw 4 lc rgb grey dt 2
    set label "Target" at 0.875, y1 left
}
plot "+" using (0.0475):(y1) every ::0::0 with points ls 1 notitle, \
     "+" using (0.4675):(y1) every ::0::0 with points ls 11 notitle
