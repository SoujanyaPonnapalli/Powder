#!/usr/bin/env python3
"""Summarize a ping-pair run: per-stream delay/gap distributions, tail rates, pauses, loss and clock sync.

    python scripts/analyze_pingpair.py outputs/pingpair/<handle>

Reads <run>/data/<host>/{summary,pause-summary,system}.jsonl (or <run>/<host>/ for a local run directory) and
writes <run>/analysis/summary.json plus a printed table. Percentiles come from the 200-per-decade log bins, so each
is exact to within one bin (about +/-1.2%). Gap/lateness/pause streams report how often values reach each threshold;
delay streams (round trip, one-way) report how often they exceed their own median by each threshold.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

BINS_PER_DECADE = 200
THRESHOLDS_MS = (2, 5, 10, 25, 50, 100, 250)
PERCENTILES = (0.5, 0.9, 0.99, 0.999, 0.9999, 0.99999)
DELAY_STREAMS = {"udp_rtt", "udp_fwd_oneway", "udp_rev_oneway", "tcp_in_oneway"}


def bin_lower_ns(b: int, bpd: int = BINS_PER_DECADE) -> float:
    return 0.0 if b == 0 else 1000 * 10 ** ((b - 1) / bpd)


def bin_mid_ns(b: int, bpd: int = BINS_PER_DECADE) -> float:
    return 500.0 if b == 0 else math.sqrt(bin_lower_ns(b, bpd) * bin_lower_ns(b + 1, bpd))


class Merged:
    def __init__(self, bpd: int = BINS_PER_DECADE):
        self.bpd = bpd   # bins per decade, as recorded in the run's meta.json
        self.bins, self.n, self.max_ns, self.minutes, self.sum_ns = defaultdict(int), 0, 0, 0, 0.0

    def add(self, bins: dict, n: int, max_ns: int, sum_ns: float):
        for k, v in bins.items():
            self.bins[int(k)] += v
        self.n += n
        self.max_ns = max(self.max_ns, max_ns)
        self.sum_ns += sum_ns
        self.minutes += 1

    def quantile(self, p: float) -> float | None:
        if not self.n:
            return None
        target, run = p * self.n, 0
        for b in sorted(self.bins):
            run += self.bins[b]
            if run >= target:
                return bin_mid_ns(b, self.bpd)
        return bin_mid_ns(max(self.bins), self.bpd)

    def excess_at_least(self, ns: float) -> int:
        """Samples at least ``ns`` above the median (bin resolution)."""
        med = self.quantile(0.5)
        return 0 if med is None else self.at_least(med + ns)

    def at_least(self, ns: float) -> int:
        """Samples in bins whose lower edge is >= ns (a bin-resolution lower bound on the true count)."""
        return sum(v for b, v in self.bins.items() if bin_lower_ns(b, self.bpd) >= ns * (1 - 1e-9))

    def lognormal_fit(self) -> dict | None:
        """Median and sigma of log(value) from the binned samples (body-weighted)."""
        pairs = [(math.log(bin_mid_ns(b, self.bpd)), v) for b, v in self.bins.items() if b > 0]
        n = sum(v for _, v in pairs)
        if n < 2:
            return None
        mean = sum(x * v for x, v in pairs) / n
        var = sum(v * (x - mean) ** 2 for x, v in pairs) / (n - 1)
        return {"median_ns": math.exp(mean), "sigma": math.sqrt(var)}


def host_dirs(run: Path) -> dict[str, Path]:
    base = run / "data" if (run / "data").is_dir() else run
    return {d.name: d for d in sorted(base.iterdir()) if d.is_dir() and (d / "summary.jsonl").exists()}


def analyze(run: Path) -> dict:
    out = {"run": run.name, "hosts": {}}
    for host, d in host_dirs(run).items():
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        bpd = int(meta.get("bins_per_decade", BINS_PER_DECADE))
        streams, counters, minutes = defaultdict(lambda: Merged(bpd)), defaultdict(int), 0
        for line in (d / "summary.jsonl").read_text().splitlines():
            row = json.loads(line)
            minutes += 1
            for name, h in row.get("streams", {}).items():
                streams[name].add(h["bins"], h["n"], h["max_ns"], h["sum_ns"])
            for k, v in row.get("counters", {}).items():
                counters[k] += v
        pause = Merged(bpd)   # pausecheck is built with the same bins as pingpair
        if (d / "pause-summary.jsonl").exists():
            for line in (d / "pause-summary.jsonl").read_text().splitlines():
                row = json.loads(line)
                pause.add(row["bins"], row["n"], row["max_ns"], row["sum_ns"])
        hours = max(minutes / 60, 1e-9)
        res = {"minutes": minutes, "bins_per_decade": bpd, "counters": dict(counters), "streams": {}}
        for name, m in sorted(streams.items()) + ([("pause", pause)] if pause.n else []):
            res["streams"][name] = {
                "n": m.n, "max_ms": m.max_ns / 1e6,
                "mean_ms": m.sum_ns / m.n / 1e6 if m.n else None,
                "percentiles_ms": {f"p{100 * p:g}": (q / 1e6 if (q := m.quantile(p)) is not None else None)
                                   for p in PERCENTILES},
                "threshold_kind": "excess_over_median" if name in DELAY_STREAMS else "absolute",
                "per_hour_at_least_ms": {str(t): (m.excess_at_least(t * 1e6) if name in DELAY_STREAMS
                                                  else m.at_least(t * 1e6)) / hours for t in THRESHOLDS_MS},
                "lognormal_fit": m.lognormal_fit(),
            }
        if (d / "system.jsonl").exists():
            rows = [json.loads(s) for s in (d / "system.jsonl").read_text().splitlines()]
            offs = [abs(r["chrony"].get("system_time_s") or 0) for r in rows]
            disp = [r["chrony"].get("root_dispersion_s") or 0 for r in rows]
            ena0, ena1 = rows[0].get("ena", {}), rows[-1].get("ena", {})
            c0, c1 = rows[0]["cpu_ticks"], rows[-1]["cpu_ticks"]
            total = sum(c1.values()) - sum(c0.values())
            res["system"] = {"samples": len(rows), "max_abs_clock_offset_ms": max(offs) * 1e3,
                             "max_root_dispersion_ms": max(disp) * 1e3,
                             "ena_counter_increase": {k: ena1.get(k, 0) - ena0.get(k, 0) for k in ena1},
                             "steal_fraction": (c1["steal"] - c0["steal"]) / total if total else None}
        out["hosts"][host] = res
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    a = ap.parse_args(argv)
    result = analyze(a.run)
    (a.run / "analysis").mkdir(exist_ok=True)
    (a.run / "analysis" / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for host, res in result["hosts"].items():
        print(f"== {host}: {res['minutes']} minutes; lost {res['counters'].get('udp_lost', 0)} of "
              f"{res['counters'].get('udp_sent', 0)} UDP probes; TCP connects {res['counters'].get('tcp_connects', 0)}")
        print(f"   {'stream':22} {'n':>11} {'p50':>8} {'p99':>8} {'p99.9':>8} {'p99.99':>8} {'max':>9}   per hour >= 5 / 25 / 100 ms"
              " (delays: above median)")
        for name, s in res["streams"].items():
            p = s["percentiles_ms"]
            f = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
            r = s["per_hour_at_least_ms"]
            print(f"   {name:22} {s['n']:>11} {f(p['p50']):>8} {f(p['p99']):>8} {f(p['p99.9']):>8} "
                  f"{f(p['p99.99']):>8} {s['max_ms']:>9.3f}   {r['5']:.3g} / {r['25']:.3g} / {r['100']:.3g}")
        if "system" in res:
            print(f"   system: {res['system']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
