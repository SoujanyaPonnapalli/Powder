# Fleet ILP ablation summary

Delta = arm - G500K, validated nines, paired by (scale, price, seed, budget). Rule: drop >= 0.03 at a point in >= 2 seeds, or mean drop >= 0.01, or cost +3% at equal nines.

| arm | pairs | mean d | min d | points d<=-0.03 (>=2 seeds) | worst mean d per (scale, price) | cost ratio @ equal nines | infeasible where FULL feasible | optimism (believed - validated) | verdict |
|---|---|---|---|---|---|---|---|---|---|
| FULL | 42 | -0.047 | -0.281 | 4 | -0.051 | 1.057 | 0 | +0.051 | instrumental |
| GAP@gap0.0001 | 42 | +0.000 | +0.000 | 0 | +0.000 | 1.000 | 0 | +0.051 | droppable |
| GAP@gap0.001 | 42 | +0.000 | -0.001 | 0 | -0.000 | 1.000 | 0 | +0.051 | droppable |
| GAP@gap0.01 | 42 | +0.001 | -0.029 | 0 | -0.003 | 0.995 | 0 | +0.050 | droppable |
| GAP@gap0.03 | 42 | +0.002 | -0.032 | 0 | -0.002 | 0.993 | 0 | +0.049 | droppable |
| GAP@gap0.1 | 42 | -0.005 | -0.098 | 0 | -0.012 | 1.010 | 0 | +0.053 | instrumental |
| GAP@gap0.3 | 42 | -0.164 | -0.435 | 11 | -0.172 | 1.002 | 0 | +0.138 | instrumental |
| NO-CONS | 42 | -0.039 | -0.320 | 4 | -0.039 | 1.041 | 0 | +0.050 | instrumental |
| NO-IMPROVE | 42 | -0.042 | -0.517 | 2 | -0.054 | 1.050 | 0 | +0.055 | instrumental |
| NO-LAT-TB | 42 | -0.032 | -0.256 | 3 | -0.040 | 1.297 | 0 | +0.037 | instrumental |
| NO-LOOP | 42 | -0.046 | -0.320 | 6 | -0.053 | 1.057 | 0 | +0.044 | instrumental |
| NO-RAND | 42 | -0.081 | -0.417 | 9 | -0.097 | nan | 0 | +0.082 | instrumental |
| NO-TB | 42 | -0.027 | -0.256 | 3 | -0.033 | 1.215 | 0 | +0.039 | instrumental |
| OLD | 36 | -0.223 | -0.881 | 12 | -0.227 | nan | 6 | +0.042 | instrumental |
| ONE-FLEET | 42 | -0.097 | -0.599 | 9 | -0.125 | 1.214 | 0 | +0.068 | instrumental |
| SIMPLE | 42 | -0.082 | -0.433 | 4 | -0.091 | 1.270 | 0 | +0.157 | instrumental |
| SIMPLE-TU | 42 | -0.010 | -0.132 | 3 | -0.013 | 1.299 | 0 | +0.119 | instrumental |
| SIMPLE-TU-TB | 42 | -0.029 | -0.138 | 3 | -0.029 | 0.954 | 0 | +0.129 | instrumental |
| TB0.001 | 42 | +0.013 | -0.004 | 0 | +0.012 | 1.193 | 0 | +0.046 | instrumental |
| TB0.005 | 42 | +0.008 | -0.078 | 0 | +0.003 | 1.080 | 0 | +0.048 | instrumental |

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
