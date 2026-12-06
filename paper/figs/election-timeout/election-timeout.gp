# Raft election-timeout what-if (no pre-vote, loaded hosts, one 1.5 s leader interruption per day) in the paper's
# LazyLog style (paper/figs/lazylog.gp, paper/figs/STYLE.md).
#
#   python scripts/figs/export_election_timeout_gnuplot.py     # -> data/*.dat, data/params.gp
#   cd paper/figs/election-timeout && gnuplot election-timeout.gp && for f in *.eps; do epstopdf "$f"; done
#
# Panels: election-timeout-availability.eps, election-timeout-elections.eps; key: election-timeout-key.eps.

load "../lazylog.gp"
load "data/params.gp"     # gap_s, stall_s, required, best_t, best_nines, xmin, xmax (from the results)

shade = "#E6E6E6"
set logscale x
set xrange [xmin:xmax]
set xtics ("5ms" 0.005, "50ms" 0.05, "0.5s" 0.5, "5s" 5, "60s" 60)
set xlabel "Election timeout"
# Timeouts up to the longest heartbeat gap under load: ordinary network silences alone trigger elections there.
set object 1 rect from xmin, graph 0 to gap_s, graph 1 fc rgb shade fs solid 1.0 noborder behind
# Longest network stall recorded in any run.
set arrow 1 from stall_s, graph 0 to stall_s, graph 1 nohead dt 2 lw 4 lc rgb grey front

set output "election-timeout-availability.eps"
# All RSMs up at once: network events independent per RSM (ls 1) or shared by every RSM (ls 3); equal from 2 s.
set ylabel "All RSMs up (nines)"
set yrange [0:6.6]
set ytics 0,1,6
set label 1 sprintf("%.2f", best_nines) at best_t, best_nines offset 0.6,0.75 left font ",21" tc rgb purple
plot "data/availability.dat" using 1:5:6:7 with yerrorbars ls 3 lw 4 notitle, \
     "" using 1:5 with linespoints ls 3 notitle, \
     "" using 1:2:3:4 with yerrorbars ls 1 lw 4 notitle, \
     "" using 1:2 with linespoints ls 1 notitle
unset label 1

set output "election-timeout-elections.eps"
set ylabel "Elections per RSM-day"
set logscale y
set yrange [0.005:1e5]
set ytics ("10^{-2}" 0.01, "1" 1, "10^2" 100, "10^4" 1e4)
plot required with lines ls 11 dt 2 notitle, \
     "data/elections.dat" using 1:2 with linespoints ls 2 notitle
unset logscale xy

# Shared key above both panels, laid out by hand (two rows).
set output "election-timeout-key.eps"
eval key_begin
unset object 1; unset arrow 1
y1 = 0.73; y2 = 0.25
set arrow 2 from 0.020, y1 to 0.075, y1 nohead ls 1
set label "All up: events per RSM" at 0.085, y1 left
set arrow 3 from 0.020, y2 to 0.075, y2 nohead ls 3
set label "All up: events shared" at 0.085, y2 left
set arrow 4 from 0.385, y1 to 0.440, y1 nohead ls 2
set label "Leader elections" at 0.450, y1 left
set arrow 5 from 0.385, y2 to 0.440, y2 nohead ls 11 dt 2
set label "Required elections" at 0.450, y2 left
set object 2 rect from 0.700, y1-0.17 to 0.755, y1+0.17 fc rgb shade fs solid 1.0 noborder
set label "Timeout {/Symbol \243} loaded gap" at 0.765, y1 left
set arrow 6 from 0.700, y2 to 0.755, y2 nohead dt 2 lw 4 lc rgb grey
set label "Longest stall" at 0.765, y2 left
plot "+" using (0.0475):(y1) every ::0::0 with points ls 1 notitle, \
     "+" using (0.0475):(y2) every ::0::0 with points ls 3 notitle, \
     "+" using (0.4125):(y1) every ::0::0 with points ls 2 notitle
