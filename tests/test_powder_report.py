"""Evidence join: PD's Powder choice lines and operator lifecycles (live plan §7)."""

from __future__ import annotations

from pathlib import Path

from powder.deploy.powder_report import build_report, parse_choices, ranking_regret

# A real v8.5.8 `add operator` line (replace-rule-down-peer, Region 67, store 6 -> 5) from the recorded fixtures.
OP_LINE = (Path(__file__).resolve().parent / "fixtures" / "powder" / "pd_replace_down_peer.txt").read_text().strip()
CHOICE = ('[2026/11/03 01:08:29.700 +00:00] [INFO] [powder.go:96] ["powder placement"] [event=replace] [region-id=67] '
          '[conf-ver=5] [version=3] [old-store=6] [candidates="[5,7,8]"] [chosen={chosen}] [score=8.7e-07] [tie=false] '
          '[capped=false] [model-id=powder-abc]')
FALLBACK = ('[2026/11/03 01:08:30.000 +00:00] [INFO] [powder.go:58] ["powder placement fallback"] [event=missing] '
            '[region-id=70] [old-store=0] [survivors="[1,2]"] [candidates=3] [reason=no_gradient_entry] '
            '[model-id=powder-abc]')


def test_choices_join_with_the_operator_that_followed():
    report = build_report([CHOICE.format(chosen=5), OP_LINE, FALLBACK])
    assert report.choices == {"placement": 1, "fallback": 1}
    assert report.fallback_reasons == {"no_gradient_entry": 1}
    assert report.followed == 1 and report.not_followed == 0 and report.picks_per_store == {5: 1}
    assert report.models == ["powder-abc"]
    other = build_report([CHOICE.format(chosen=7), OP_LINE])
    assert other.not_followed == 1


def test_ranking_regret_uses_exact_values():
    choices = parse_choices([CHOICE.format(chosen=5)])
    exact = {5: 1.0e-6, 7: 0.9e-6, 8: 2e-6}
    assert ranking_regret(choices, lambda c, s: exact[s]) == [1.0e-6 / 0.9e-6 - 1.0]
