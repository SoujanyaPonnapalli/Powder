#!/usr/bin/env python3
"""Write the gradient-table fixture shared by Python and PD's Go scorer (pkg/schedule/powder/testdata).

Real Markov gradients (RF=3 NO_ORPHANS, RF=5 COLLAPSED_PIPELINE) over hand-made stores, plus the expected ranking of
several candidate menus computed by ``GradientTable.rank``. tests/test_powder_go_fixture.py checks that Python still
produces exactly this; the Go test checks that the patched PD does.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from powder.deploy.pd_gradients import RepairWaveCap, build_gradient_table  # noqa: E402
from powder.deploy.pd_oracle import StoreSignature  # noqa: E402
from powder.markov_builders.common import ExtractedRates  # noqa: E402
from powder.simulation import Exponential, RaftLikeProtocol  # noqa: E402

OUT = ROOT / "tests" / "fixtures" / "powder"
REGIONS = ["us-east-1", "us-east-2", "us-west-1", "us-west-2"]


def rates(f, rec, dl):
    return ExtractedRates(f, rec, dl, 1 / 120.0, 0.116, 1 / 600.0)


def stores():
    out, sigs, cost = {}, {}, {}
    sid = 0
    for r, region in enumerate(REGIONS):
        for k in range(4):
            sid += 1
            f = 1.65e-7 * (1 + 0.6 * k + 0.1 * r)
            rec = 7.4e-4 / (1 + 0.5 * (k % 2))
            dl = 0.0 if (sid % 7 == 0) else 7.6e-9 * (1 + k)
            out[sid] = rates(f, rec, dl)
            sigs[sid] = StoreSignature(f"m{sid:05d}", region, f"{region}_az{k % 3 + 1}", f"tikv-{sid}")
            cost[sid] = 0.5 + 0.05 * k
    # an exact twin of store 2 that is cheaper: forces a tie broken by cost
    out[17], sigs[17], cost[17] = out[2], StoreSignature("m00017", REGIONS[0], f"{REGIONS[0]}_az2", "tikv-17"), 0.3
    return out, sigs, cost


def main() -> None:
    store_rates, sigs, cost = stores()
    placements = [(1, 5, 9), (2, 6, 13), (1, 5, 9, 13, 3)]
    table = build_gradient_table(placements, store_rates, sigs, cost,
                                 protocol=RaftLikeProtocol(election_time_dist=Exponential(0.2)),
                                 model_id="fixture-v1", tie_rel=0.01, cap=RepairWaveCap(0.25, 4, 600.0))
    cases = []
    for placement in placements:
        for old in placement:
            survivors = [s for s in placement if s != old]
            cands = {s: float(10 * ((s * 7) % 5)) for s in store_rates if s not in placement}
            ranked, entry, reason = table.rank(survivors, old, cands)
            cases.append({"survivors": survivors, "old": old, "region_scores": {str(k): v for k, v in cands.items()},
                          "expected": [{"store_id": s, "score": u, "tie": t} for s, u, t in ranked],
                          "reason": reason})
    cases.append({"survivors": [3, 4], "old": 0, "region_scores": {"8": 0.0}, "expected": [],
                  "reason": "no_gradient_entry"})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gradient_table.json").write_text(json.dumps(table.to_dict(), indent=1, allow_nan=False) + "\n")
    (OUT / "expected_rankings.json").write_text(json.dumps({"cases": cases}, indent=1, allow_nan=False) + "\n")
    print(f"wrote {OUT}: {len(cases)} cases")


if __name__ == "__main__":
    main()
