"""Test registered rules with synthetic edge cases and public account evidence."""

import numpy as np
import pandas as pd
import pytest

from .accounts import scenarios, top
from .contract import (
    ALPHA,
    CODES,
    COL,
    FACTORS,
    KEY,
    MANIFEST,
    OUT,
    PERIODS,
    REGISTRY,
    RISK,
    SCENARIOS,
    digest,
    read,
    registry,
)
from .strategies import blend, independent, shuffled


def cross(n=32):
    base = pd.DataFrame(
        {
            "signal_date": pd.Timestamp("2020-02-03"),
            "instrument_id": [f"x{i:02}" for i in range(n)],
            "score": np.arange(n, dtype=float),
        }
    )
    idx = pd.MultiIndex.from_frame(base[KEY])
    raw = pd.DataFrame({key: -np.arange(n) for key in FACTORS}, index=idx)
    return base, raw, pd.Series(True, index=idx)


@pytest.mark.parametrize("weight", [0.05, 0.10])
def test_exact_blend_order(weight):
    base, raw, ok = cross()
    raw.iloc[-2, :] = 999
    ma = blend(base, raw, ok, weight)
    wanted = (1 - weight) * base.score.rank(pct=True) + weight * raw.rank(pct=True).mean(
        axis=1
    ).to_numpy()
    expected = base.assign(score=wanted).sort_values(
        ["score", "instrument_id"], ascending=[False, True]
    )
    assert ma.instrument_id.tolist() == expected.instrument_id.tolist()


def test_partial_outage_and_blocked_slots_keep_exact_positions():
    base, raw, ok = cross(80)
    ok.iloc[-2] = False
    raw.iloc[-3, 0] = np.nan
    raw.iloc[-4, :] = 999  # A high signal that can overtake the nearest eligible name.
    blended = blend(base, raw, ok, 0.1)
    assert blended.instrument_id.iloc[1:3].tolist() == ["x78", "x77"]
    assert blended.instrument_id.iloc[0] == "x76"
    assert len(blended) == len(base) and blended.instrument_id.is_unique
    fallback = blend(base, raw * np.nan, ok, 0.1)
    pd.testing.assert_frame_equal(
        fallback, base.iloc[::-1].reset_index(drop=True), check_exact=True
    )


def test_independent_only_external_complete_tie_by_id():
    _, raw, _ = cross()
    raw.iloc[0, 0] = np.nan
    raw.iloc[1:5] = 1
    b = independent(raw.iloc[::-1])
    assert b.instrument_id.tolist() == ["x01", "x02"]
    assert (b.allocation_multiplier == 1).all()
    assert independent(raw * np.nan).empty


def test_shuffle_reproducible_and_vectors_do_not_cross_sessions():
    _, raw, _ = cross()
    other = (
        raw.rename(index={pd.Timestamp("2020-02-03"): pd.Timestamp("2020-02-04")}, level=0)
        + 100
    )
    source = pd.concat([raw, other])
    result = shuffled(source)
    pd.testing.assert_frame_equal(result, shuffled(source))
    assert not result.equals(source) and result.index.equals(source.index)
    for day, t in result.groupby(level=0):
        assert sorted(map(tuple, t.values)) == sorted(map(tuple, source.loc[day].values))


def test_no_promotion_when_first_unavailable():
    f, x, _ = cross(4)
    o = f.assign(allocation_multiplier=0.75)
    e = pd.DataFrame(
        {"sealed": [False, False, False, True], "gap": [0, 0, 0.07, 0.09]}, index=x.index
    )
    s = scenarios(o, e)
    for key in ("S3", "S5"):
        y = s[key][0]
        assert y.instrument_id.tolist() == ["x02"]
        assert len(y) == 1 and y.allocation_multiplier.iloc[0] * 0.3 == pytest.approx(
            0.75 * 0.1
        )
    assert s["S4"][0].allocation_multiplier.tolist() == [0.375, 0.375]
    for key, bps in [("S1", 10), ("S2", 20)]:
        pd.testing.assert_frame_equal(s[key][0], top(o))
        assert s[key][1] == {"buy_extra_slippage_bps": bps}


def test_no_reserve_on_two_blocks():
    f, x, _ = cross(4)
    events = pd.DataFrame(
        {"sealed": [False, False, True, True], "gap": [0, 0, 0.09, 0.09]}, index=x.index
    )
    stress = scenarios(f.assign(allocation_multiplier=1.0), events)
    assert stress["S5"][0].empty and stress["S3"][0].empty


def test_contract_is_bound_to_frozen_heads_and_risk():
    spec = read(MANIFEST)
    assert (
        spec["periods"] == PERIODS and spec["codes"] == CODES and spec["scenarios"] == SCENARIOS
    )
    assert digest(REGISTRY) == spec["registry_sha256"] and REGISTRY.read_text() == registry()
    assert not spec["PRODUCTION_CONFIG_CHANGED"] and not spec["AUTO_PROMOTE"]
    assert spec["reference"]["completed_trades"] == 2158
    hist = read(RISK.with_name("report.json"))
    assert digest(ALPHA) == hist["source_sha256"] and digest(RISK) == hist["output_sha256"]
    assert list(pd.read_parquet(RISK).columns) == COL


def test_technical_receipts_and_controls():
    assert read(OUT / "anchor.json")["exact_trades"]
    rows = read(OUT / "native_receipts.json")
    assert len(rows) == 48 and all(r["accounting_pass"] for r in rows)
    assert all(
        r["label_check"]["status"] == "exact" for r in rows if r["validation_hooks"] is None
    )
    zero = {r["nav_sha256"] for r in rows if r["group"] == "ALLNAN"}
    assert zero == {read(OUT / "anchor.json")["nav_sha256"]}
    c = pd.read_csv(OUT / "controls.csv")
    assert len(c) == 24 and (c.allnan_max_nav_error == 0).all()
    assert read(OUT / "ordering_checks.json")["pre_2024_invariant"]


def test_receipts_universe_gate_and_rank1():
    stats = read(OUT / "stats.json")
    assert stats["frozen_manifest_sha256"] == digest(MANIFEST)
    assert all(digest(OUT / f) == h for f, h in stats["tables_sha256"].items())
    metrics = pd.read_csv(OUT / "metrics.csv")
    assert len(metrics) == 144
    ref = metrics.query("code=='R7_REF' and scenario=='S0' and period=='full'").iloc[0]
    assert ref.sharpe == pytest.approx(read(MANIFEST)["reference"]["sharpe_zero_rate"])
    slots = pd.read_csv(OUT / "first_slot.csv")
    assert (
        slots.first_signal_and_target_exact.all()
        and slots.max_target_fraction_error.max() < 1e-12
    )
    s0 = slots.query("scenario=='S0'")
    assert s0.matched_first_fills.eq(1060).all() and s0.same_first_orders.eq(1238).all()
    assert s0.different_lots_on_matched.gt(0).all()


def test_decision_and_summary_are_consistent_with_the_registered_family():
    from .summary import summary

    d = read(OUT / "decision.json")
    assert d["decision"] == read(OUT / "stats.json")["decision"]
    assert not d["PRODUCTION_CONFIG_CHANGED"] and not d["AUTO_PROMOTE"]
    assert all(digest(OUT / f) == expected for f, expected in d["evidence_sha256"].items())
    pd.testing.assert_frame_equal(
        summary(), pd.read_csv(OUT / "candidate_summary.csv"), rtol=1e-12, atol=1e-12
    )
    assert set(d["candidates"]) == set(CODES)
    assert all(d["candidates"][c]["status"] == "PASS" for c in d["ready_for_review"])


def test_interceptions_reconcile_and_skip_never_replaces():
    observed = pd.read_csv(OUT / "interceptions.csv").query("period=='full'").set_index("code")
    effect = pd.read_csv(OUT / "order_effects.csv").set_index("code")
    for c in ["P2_HALF", "P2_SKIP"]:
        assert observed.at[c, "affected_trades"] == effect.at[c, "full_old_fills"]
        assert observed.at[c, "mean_ret"] == pytest.approx(effect.at[c, "full_old_mean_ret"])
        assert effect.at[c, "different_first"] == 0
    assert effect.at["P2_SKIP", "full_new_fills"] == 0
    assert effect.at["P2_SKIP", "different_set"] == observed.at["P2_SKIP", "triggered"]
