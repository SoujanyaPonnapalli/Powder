# Fleet ILP ablation summary

Delta = arm - FULL, validated nines, paired by (scale, price, seed, budget). Rule: drop >= 0.03 at a point in >= 2 seeds, or mean drop >= 0.01, or cost +3% at equal nines.

| arm | pairs | mean d | min d | points d<=-0.03 (>=2 seeds) | worst mean d per (scale, price) | cost ratio @ equal nines | infeasible where FULL feasible | optimism (believed - validated) | verdict |
|---|---|---|---|---|---|---|---|---|---|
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

FULL optimism (believed - validated): +0.051 nines over 42 points.

## Compute per (scale, price, seed) run

| arm | scale | runs | new-pipeline CPU-s (mean) | Gurobi s | exact-MC placements | table entries | candidates per budget |
|---|---|---|---|---|---|---|---|
| FULL | 1 | 6 | 1751 | 99 | 614 | 7484 | 2529 |
| NO-CONS | 1 | 6 | 1847 | 104 | 628 | 7444 | 2529 |
| NO-IMPROVE | 1 | 6 | 857 | 85 | 602 | 2068 | 2571 |
| NO-LOOP | 1 | 6 | 292 | 30 | 277 | 7467 | 2529 |
| NO-RAND | 1 | 6 | 620 | 65 | 493 | 1041 | 1110 |
| ONE-FLEET | 1 | 6 | 507 | 46 | 387 | 1709 | 482 |
| SIMPLE | 1 | 6 | 8973 | 17 | 15814 | 0 | 2618 |
| SIMPLE-TU | 1 | 6 | 8790 | 12 | 15521 | 16 | 2571 |
| SIMPLE-TU-TB | 1 | 6 | 10182 | 19 | 15521 | 16 | 2571 |
