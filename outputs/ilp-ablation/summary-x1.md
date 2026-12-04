# Fleet ILP ablation summary

Delta = arm - FULL, validated nines, paired by (scale, price, seed, budget). Rule: drop >= 0.03 at a point in >= 2 seeds, or mean drop >= 0.01, or cost +3% at equal nines.

| arm | pairs | mean d | min d | points d<=-0.03 (>=2 seeds) | worst mean d per (scale, price) | cost ratio @ equal nines | infeasible where FULL feasible | optimism (believed - validated) | verdict |
|---|---|---|---|---|---|---|---|---|---|
| G500K | 42 | +0.047 | -0.047 | 0 | +0.044 | 0.948 | 0 | +0.051 | droppable |
| GAP@gap0.0001 | 42 | +0.048 | -0.047 | 0 | +0.045 | 0.948 | 0 | +0.051 | droppable |
| GAP@gap0.001 | 42 | +0.048 | -0.047 | 0 | +0.045 | 0.948 | 0 | +0.051 | droppable |
| GAP@gap0.01 | 42 | +0.049 | -0.022 | 0 | +0.041 | 0.964 | 0 | +0.050 | droppable |
| GAP@gap0.03 | 42 | +0.049 | -0.050 | 0 | +0.042 | 0.959 | 0 | +0.049 | droppable |
| GAP@gap0.1 | 42 | +0.043 | -0.118 | 0 | +0.032 | 0.973 | 0 | +0.053 | droppable |
| GAP@gap0.3 | 42 | -0.117 | -0.402 | 10 | -0.121 | 1.017 | 0 | +0.138 | instrumental |
| NO-CONS | 42 | +0.009 | -0.045 | 1 | +0.005 | 1.013 | 0 | +0.050 | instrumental |
| NO-IMPROVE | 42 | +0.005 | -0.324 | 2 | -0.010 | 1.033 | 0 | +0.055 | instrumental |
| NO-LAT-TB | 42 | +0.015 | -0.027 | 0 | +0.011 | 1.129 | 0 | +0.037 | instrumental |
| NO-LOOP | 42 | +0.001 | -0.158 | 1 | -0.002 | 1.024 | 0 | +0.044 | instrumental |
| NO-RAND | 42 | -0.033 | -0.162 | 4 | -0.046 | 1.085 | 0 | +0.082 | instrumental |
| NO-TB | 42 | +0.020 | -0.027 | 0 | +0.018 | 1.121 | 0 | +0.039 | instrumental |
| OLD | 36 | -0.207 | -0.850 | 12 | -0.207 | 1.467 | 6 | +0.042 | instrumental |
| ONE-FLEET | 42 | -0.050 | -0.402 | 7 | -0.074 | 1.172 | 0 | +0.068 | instrumental |
| SIMPLE | 42 | -0.035 | -0.285 | 5 | -0.040 | 1.116 | 0 | +0.157 | instrumental |
| SIMPLE-TU | 42 | +0.037 | -0.151 | 0 | +0.037 | 1.103 | 0 | +0.119 | instrumental |
| SIMPLE-TU-TB | 42 | +0.019 | -0.081 | 1 | +0.015 | 0.950 | 0 | +0.129 | instrumental |
| TB0.001 | 42 | +0.061 | -0.024 | 0 | +0.056 | 1.032 | 0 | +0.046 | instrumental |
| TB0.005 | 42 | +0.056 | -0.099 | 0 | +0.047 | 1.000 | 0 | +0.048 | droppable |

FULL optimism (believed - validated): +0.051 nines over 42 points.

## Compute per (scale, price, seed) run

| arm | scale | runs | new-pipeline CPU-s (mean) | Gurobi s | exact-MC placements | table entries | candidates per budget |
|---|---|---|---|---|---|---|---|
| FULL | 1 | 6 | 1751 | 99 | 614 | 7484 | 2529 |
| G500K | 1 | 6 | 55921 | 20 | 15744 | 16 | 2580 |
| GAP@gap0.0001 | 1 | 6 | 130 | 19 | 15744 | 16 | 2580 |
| GAP@gap0.001 | 1 | 6 | 131 | 18 | 15744 | 16 | 2580 |
| GAP@gap0.01 | 1 | 6 | 82 | 12 | 15744 | 16 | 2580 |
| GAP@gap0.03 | 1 | 6 | 62 | 10 | 15744 | 16 | 2580 |
| GAP@gap0.1 | 1 | 6 | 30 | 5 | 15744 | 16 | 2580 |
| GAP@gap0.3 | 1 | 6 | 17 | 3 | 15744 | 16 | 2580 |
| NO-CONS | 1 | 6 | 1847 | 104 | 628 | 7444 | 2529 |
| NO-IMPROVE | 1 | 6 | 857 | 85 | 602 | 2068 | 2571 |
| NO-LOOP | 1 | 6 | 292 | 30 | 277 | 7467 | 2529 |
| NO-RAND | 1 | 6 | 620 | 65 | 493 | 1041 | 1110 |
| ONE-FLEET | 1 | 6 | 507 | 46 | 387 | 1709 | 482 |
| SIMPLE | 1 | 6 | 8973 | 17 | 15814 | 0 | 2618 |
| SIMPLE-TU | 1 | 6 | 8790 | 12 | 15521 | 16 | 2571 |
| SIMPLE-TU-TB | 1 | 6 | 10182 | 19 | 15521 | 16 | 2571 |
| TB0.001 | 1 | 6 | 120 | 17 | 15744 | 16 | 2580 |
| TB0.005 | 1 | 6 | 119 | 17 | 15744 | 16 | 2580 |
