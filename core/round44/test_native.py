"""Synthetic mask, causality, controls and native integration tests."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from core.round44 import native as n


def frame(values=(1., 2., 3., 4.)):
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(["2023-12-29", "2024-01-02"]), ["a", "b"]], names=n.KEYS)
    return pd.DataFrame({"abc": values}, index=index)


def test_cash_reset_and_fee_matrix():
    tasks = n._schedule([n.REF, "test"], "S0")
    assert len(tasks) == len(set(tasks)) == 32
    for year in range(2018, 2026):
        assert (f"reset_{year}", "S0", n.REF) in tasks
    assert len(n._schedule([n.REF], "FUTURE")) == 2
    assert n.COSTS[n.FEES["S3"]] == {"historical_stamp_tax": True}
    assert n.STAGES["stage2"] == ("2026-01-01", "2026-07-24")
    assert "reset_2026" not in n.STAGES


def test_control_checks_holdout_day_and_cross_day_swaps():
    def record(x):
        s = n._signature(x.abc)
        return {"abc": {k: s for k in ("raw", "ten", "five")}}

    ref = record(frame())
    n._control_inputs(ref, record(frame((1., 2., 4., 3.))), "FUTURE")
    n._control_inputs(ref, record(frame((2., 1., 4., 3.))), "SHUFFLE")
    with pytest.raises(ValueError, match="input prefix"):
        n._control_inputs(ref, record(frame((2., 1., 4., 3.))), "FUTURE")
    with pytest.raises(ValueError, match="daily distribution"):
        n._control_inputs(ref, record(frame((1., 3., 2., 4.))), "SHUFFLE")
    with pytest.raises(ValueError, match="no effect"):
        n._control_inputs(ref, ref, "SHUFFLE")


def test_nulls_missing_residual_and_cutoff():
    x = frame()
    blank = x * np.nan
    zero = x * 0
    n._input(blank, {"five": zero, "ten": blank}, "ALLNAN")
    with pytest.raises(ValueError, match="Nonzero residual"):
        n._input(blank, {"five": x, "ten": blank}, "S0")
    with pytest.raises(ValueError, match="ALLNAN"):
        n._input(x, {"five": zero, "ten": zero}, "ALLNAN")
    with pytest.raises(ValueError, match="factor keys"):
        n._validated_panel(pd.concat([x, x]))
    last = frame()
    last.index = last.index.set_levels(pd.DatetimeIndex([n.PREFIX, n.CUT]), level=0)
    assert len(n._validated_panel(last)) == 2
    last.index = last.index.set_levels(pd.DatetimeIndex([n.PREFIX, n.CUT + pd.Timedelta(days=1)]), level=0)
    with pytest.raises(ValueError, match="Post-cutoff"):
        n._validated_panel(last)


def test_overlay_valid_gap_sample_stdev_zero_and_clip():
    dates = pd.to_datetime(["2022-01-03"] * 4 + ["2022-01-04"] * 2 + ["2022-01-05"] * 2)
    pred = pd.DataFrame({"trade_date": dates, "instrument_id": list("abcdabab"),
                         "d1_open_gap": [-.01, 0., .03, -.011, 0., .02, .03, -.02]})
    base = pred[n.KEYS].rename(columns={"trade_date": "signal_date"}).assign(score=.5)
    v = pd.Series([1., 2., np.nan, 1000., 4., 4., 1., 3.],
                  index=pd.MultiIndex.from_frame(pred[n.KEYS]))
    out = n._overlay(base, pred, v)
    np.testing.assert_allclose(out.score, [.52, .54, .5, .5, .5, .5, .5, .5])
    v.iloc[:3] = [10., 11., 12.]
    assert n._overlay(base, pred, v).score.iloc[0] == pytest.approx(.56)
    n._same(n._overlay(base, pred, v * np.nan), base)


def test_sizing_recomputed_on_new_top2():
    day = pd.Timestamp("2022-07-05")
    head = pd.DataFrame({"signal_date": day, "instrument_id": ["600000", "600001", "300002"],
                         "score": [.7, .6, .5]})
    market = pd.DataFrame({"trade_date": [day], "market_up_ratio": [.7], "market_limit_count": [1]})
    auction = pd.DataFrame({"signal_date": [day], "auction_score": [.5]})
    style = pd.DataFrame({"signal_date": [day, day], "board": ["main", "chinext"], "style_score": [.1, .9]})
    inputs = (head[n.SIG].assign(d1_open_gap=0.), market, (auction, style))
    changed = head.assign(score=[.7, .6, .8])
    old = n._plan(head, head, inputs)
    new = n._plan(head, changed, inputs)
    assert old["signals"].allocation_multiplier.eq(.75).all()
    assert new["signals"].allocation_multiplier.eq(1.).all()
    assert new["signals"].instrument_id.iloc[0] == "300002"


def test_daily_exits_and_starting_capital():
    x = pd.DataFrame({"trade_date": pd.date_range("2023-01-01", periods=3),
                      "total_asset": [300000., 309000., 306000.]})
    x["daily_return"] = x.total_asset / x.total_asset.shift(fill_value=300000) - 1
    tr = pd.DataFrame({"actual_exit_date": x.trade_date.iloc[[1, 1, 2]], "net_pnl": [3., -1., 0.]})
    out = n._daily(x, tr)
    assert out.trades.tolist() == [0, 2, 1] and out.wins.tolist() == [0, 1, 0]
    with pytest.raises(ValueError, match="Out-of-stage"):
        n._daily(x, tr.assign(actual_exit_date=pd.Timestamp("2024-01-04")))
    with pytest.raises(ValueError, match="capital"):
        n._daily(x.iloc[1:], tr)


def test_mask_maturity_and_null_seed_parity(tmp_path):
    # A larger checkout test run may have cached a system-wide reader module.
    # Exercise this checkout and its optional-column contract in a fresh process.
    subprocess.run([sys.executable, "-B", "-c",
                    "from core.round44.test_native import _synthetic, Path, sys; _synthetic(Path(sys.argv[1]))",
                    str(tmp_path)], check=True, cwd=n.REPO,
                   env={**os.environ, "PYTHONPATH": ".:src", "OMP_NUM_THREADS": "1"})


def _synthetic(tmp_path):
    head = n.HEADS["ten"]
    def panel(year):
        z = pd.DataFrame({"trade_date": pd.Timestamp(year, 1, 5), "instrument_id": list("abcdef")})
        for j, field in enumerate(head.features):
            z[field] = np.roll(np.arange(len(z), dtype=float), j)
        z[head.target] = np.linspace(-.1, .1, len(z))
        z[head.label_end_column] = z.trade_date + pd.Timedelta(days=5)
        return z
    source = pd.concat([panel(y) for y in range(2014, 2019)], ignore_index=True)
    source.loc[source.trade_date.eq("2017-01-05") & source.instrument_id.eq("a"),
               head.label_end_column] = pd.Timestamp(2018, 1, 1)
    fit = n.baseline.fit_panel(head, source, 2018)
    assert len(fit) == 17 and fit.trade_date.dt.year.min() == 2015
    forecast = panel(2018)
    forecast[head.target] = np.nan
    forecast.drop(columns=head.label_end_column, inplace=True)
    # Exercise the content-addressed fork pool, including multiple factors
    # making identical all-null annual requests.
    def folds(h, _):
        for year in range(2018, 2027):
            a, b = fit.copy(), forecast.copy()
            a.trade_date += pd.DateOffset(years=year-2018)
            a[h.label_end_column] += pd.DateOffset(years=year-2018)
            b.trade_date += pd.DateOffset(years=year-2018)
            yield year, a, b

    n._folds = folds
    n.HEADS = {"ten": head}
    keys = pd.MultiIndex.from_frame(source[n.KEYS])
    nulls = pd.DataFrame({"x": np.nan, "y": np.nan}, index=keys)
    scored, audit, jobs = n._fit_heads(nulls, {"ten": ()}, tmp_path/"pool", 2)
    n._same(scored["ten", "x"], scored["ten", "y"])
    assert len(audit) == 9*5 and len(jobs) == 9*2
    fit[n.SYMBOL] = forecast[n.SYMBOL] = np.nan
    job = ("ten", 2018, "test_add", n.SYMBOL, fit, forecast, {}, {}, tmp_path, tmp_path, True)
    _, preds, rows, reused = n.models._one(job)
    assert len(preds) == 6 and not reused and tuple(r["seed"] for r in rows) == n.SEEDS
    assert all(r["new_fit_observed"] == 0 and r["new_forecast_observed"] == 0 for r in rows)
    _, cached, _, reused = n.models._one(job)
    assert reused
    n._same(preds, cached)
    _, original, _, _ = n.models._one(("ten", 2018, "test_original", None,
                                      fit.drop(columns=n.SYMBOL), forecast.drop(columns=n.SYMBOL),
                                      {}, {}, tmp_path, tmp_path, True))
    n._same(preds, original)


def test_synthetic_cash_book_and_reuse(tmp_path):
    subprocess.run([sys.executable, "-B", "-c",
                    "from core.round44.test_native import _synthetic_book, Path, sys; _synthetic_book(Path(sys.argv[1]))",
                    str(tmp_path)], check=True, cwd=n.REPO,
                   env={**os.environ, "PYTHONPATH": ".:src", "OMP_NUM_THREADS": "1"})


def _synthetic_book(root):
    days = pd.bdate_range("2018-01-03", periods=12)
    bars = pd.MultiIndex.from_product([days, ["a", "b"]], names=n.KEYS).to_frame(index=False)
    bars = bars.assign(open=10., high=10.3, low=9.95, close=10.2, pre_close=10.,
                       volume=1.e6, limit_up=11., limit_down=9., paused=False)
    prepared = n.accounts.native.prepare_fixed_sleeve_market(bars)
    scores = bars[n.KEYS].rename(columns={"trade_date": "signal_date"}).assign(
        score=np.tile([.9, .6], len(days)), allocation_multiplier=1.)
    n._market = lambda version: prepared
    n.STAGES = {"reset_2018": n.STAGES["reset_2018"]}
    args = (root, "S0", "test", "test", {n.REF: scores}, {},
            {n.REF: {"daily_risk": {"complete": "test"}}}, 1)
    first, manifest = n._books(*args)
    second, again = n._books(*args)
    daily = first[n.REF, "reset_2018", "S0"]
    n._same(daily, second[n.REF, "reset_2018", "S0"])
    assert len(manifest) == 1 and manifest == again
    assert daily.total_asset.iloc[0] == 300000 and daily.trades.sum() > 0
