"""Numerical cross-checks on deterministic synthetic cash books."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from core.round44 import stats as s


def test_holm_includes_untested_and_both_phases():
    p = [.06, .001, .012]
    np.testing.assert_allclose(s.holm(p, 8), [.36, .008, .084])
    tests = pd.DataFrame({"code": ["alpha"]*4, "period": list(s.PERIODS),
                          "p_raw": [.02, .01, 0., 0.], "p_sharpe": [.001, .004, 0., 0.]})
    out = s._adjust(tests, 5)
    np.testing.assert_allclose(out.p_holm[:2], [.18, .10])
    np.testing.assert_allclose(out.p_sharpe_holm[:2], [.010, .036])
    assert out.p_holm[2:].isna().all()
    with pytest.raises(ValueError):
        s.holm(p, 2)


def test_hac_and_centered_tail():
    x = np.random.default_rng(42).normal(.001, .01, 91)
    z = x-x.mean()
    lrv = sum((1-abs(i-j)/21)*z[i]*z[j] for i in range(len(x))
              for j in range(len(x)) if abs(i-j) <= 20) / len(x)
    assert s.hac_right(x) == pytest.approx(norm.sf(x.mean()/np.sqrt(lrv/len(x))))
    assert s.hac_right(x)+s.hac_right(-x) == pytest.approx(1)
    assert s.hac_right(x*0) == 1.
    assert s._sharpe_test(np.array([.1, .3, .8, np.nan]), .25) == 3/5
    assert s._sharpe_test(np.zeros(5000), .2) == pytest.approx(1/5001)


def test_circular_blocks_share_dates_and_match_direct_tail():
    # Includes an incomplete last block and wraparound.
    x = np.random.default_rng(2033).normal(0, .01, size=(47, 3))
    x[:, 1] = x[:, 0]
    growth, sr = s._draws(x, draws=125, block=20, seed=400)
    rng = np.random.default_rng(400)
    for row in range(125):
        ids = ((rng.integers(len(x), size=(3, 1))+np.arange(20)) % len(x)).ravel()[:len(x)]
        daily = x[ids]
        value = np.log1p(daily).mean(axis=0)
        sharpe = daily.mean(axis=0)/daily.std(ddof=1, axis=0)*np.sqrt(252)
        np.testing.assert_allclose(growth[row], value-value[0], atol=1.e-14)
        np.testing.assert_allclose(sr[row], sharpe-sharpe[0], atol=1.e-11)
    assert np.all(sr[:, :2] == 0)


def test_daily_dsr_floor_and_attempt_penalty():
    daily = np.random.default_rng(789).normal(.001, .02, 180)
    x = s.dsr(daily, 0., 20)
    assert x["deflation_sd"] == pytest.approx(1/np.sqrt(179))
    assert s.dsr(daily, 0., 200)["dsr"] < x["dsr"] < s.dsr(daily, 0., 1)["dsr"]
    assert np.isnan(s.dsr(np.zeros(42), 1., 2)["dsr"])


def account(days, changes):
    nav = s.INITIAL*np.cumprod(1.+np.array(changes))
    r = nav/np.r_[s.INITIAL, nav[:-1]]-1
    return pd.DataFrame({"trade_date": days, "total_asset": nav, "daily_return": r,
                         "trades": (r != 0).astype(int), "wins": (r > 0).astype(int)})


def test_carry_slice_honours_first_day_loss_and_previous_close():
    days = pd.to_datetime(["2023-12-27", "2023-12-29", "2024-01-02", "2024-01-05"])
    x = account(days, [0., .20, -.1, .20])
    stats, r = s._slice(x, 2024, 2024)
    assert stats["start_nav"] == 360000
    assert stats["net_return"] == pytest.approx(.08)
    assert stats["max_dd"] == pytest.approx(.1)
    assert stats["cagr"] == pytest.approx(1.08**(365.25/7)-1)
    assert r[0] == pytest.approx(-.1)
    assert stats["trades"] == 2 and stats["win_rate"] == .5


def fixtures():
    rng = np.random.default_rng(311)
    sessions = {year: pd.bdate_range(f"{year}-01-02", periods=32) for year in range(2018, 2026)}
    sessions[2026] = pd.bdate_range(end=s.END, periods=60)
    main, placebo = {}, {}
    for stage in (*s.PRIMARY, *(f"reset_{y}" for y in range(2018, 2026))):
        days = (pd.DatetimeIndex(np.concatenate([sessions[y] for y in range(2018, 2026)]))
                if stage == "stage1" else sessions[2026 if stage == "stage2" else int(stage[-4:])])
        changes = rng.normal(.0002, .009, size=len(days))
        for fee in (s.FEES if stage in s.PRIMARY else ["S0"]):
            for code in (s.REF, "candidate", "same"):
                x = changes - int(fee[-1])*.00001
                if code == "candidate":
                    x = x + .0002
                x[0] = 0.
                main[code, stage, fee] = account(days, x)
                if fee == "S0" and stage in s.PRIMARY:
                    placebo[code, stage, fee] = main[s.REF, stage, fee].copy()
    return main, placebo


def test_export_s0_stresses_resets_slices_and_placebo(tmp_path):
    main, placebo = fixtures()
    result = s.run(main, placebo, tmp_path, family_size=37)
    paired = result["paired"].set_index(["code", "period"])
    assert len(result["yearly"]) == 9*3*4 and len(result["resets"]) == 9*3
    assert len(result["metrics"]) == 4*3*4 and len(paired) == 4*3
    assert paired.loc["candidate", "reset_wins"].sum() == 17
    assert paired.loc[("same", "stage1"), "reset_ties"] == 8
    assert paired.loc[("same", "stage2"), "p_sharpe_holm"] == 1.
    assert paired.loc[("candidate", "stage1"), "holm_size"] == 74
    assert paired.loc[("candidate", "stage2"), "p_sharpe_holm"] == pytest.approx(74/5001)
    assert paired.loc[("candidate", "stage2"), "dsr_trials"] == 37
    assert paired.loc[("candidate", "stage2"), "delta_sharpe_low"] > 0
    assert len(result["placebo"]) == 12
    assert set(result["placebo"].delta_return) == {0.}
    assert (tmp_path/"paired.csv").is_file()
    assert json.loads((tmp_path/"stats_method.json").read_text())["untested_per_phase_assigned_one"] == 35


def test_bad_calendars_unpaired_returns_and_missing_controls_rejected():
    main, placebo = fixtures()
    with pytest.raises(ValueError, match="Incomplete placebo"):
        s._accounts(main, {}, 2)
    main["candidate", "stage2", "S0"] = main["candidate", "stage2", "S0"].iloc[:-1]
    with pytest.raises(ValueError, match="calendars"):
        s._accounts(main, placebo, 4)
