"""Synthetic-panel tests. Nothing in these tests opens a historical file."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.round42 import signals as s

FACTORS = [f"{i:016x}" for i in range(13)]


def _panel(years=range(2018, 2024), sessions=50):
    dates = pd.DatetimeIndex(
        [d for y in years for d in pd.bdate_range(f"{y}-02-01", periods=sessions)]
    )
    names = [f"I{i:02d}" for i in range(12)]
    idx = pd.MultiIndex.from_product([dates, names], names=s.KEY)
    n = len(idx)
    rng = np.random.default_rng(77)
    features = pd.DataFrame(rng.normal(size=(n, 13)), index=idx, columns=FACTORS)
    second = np.arange(n) % 12 == 1
    risky = np.arange(len(dates)) % 3 == 0
    features.loc[second, FACTORS[0]] = np.where(risky, 5.0, -5.0)
    pct = features[FACTORS[0]].groupby(level=0).rank(pct=True)
    p = pd.DataFrame(
        rng.normal(size=(n, len(s.FIVE_FEATURES))), index=idx, columns=s.FIVE_FEATURES
    )
    p["g0_turnover"] = pct
    p[s.Y] = 0.025 - 0.12 * pct
    p[s.EXIT] = idx.get_level_values(0) + pd.Timedelta(days=1)
    alpha = idx.to_frame(index=False)
    alpha["score"] = np.tile(np.linspace(0.99, 0.13, len(names)), len(dates))
    ref = alpha.assign(allocation_multiplier=0.75)
    fills = p.loc[second, [s.EXIT, s.Y]].rename(columns={s.Y: "ret"}).reset_index()
    return dates, features, p, alpha, ref, fills


def test_screen_uses_runner_fills_and_daily_controls_without_direction_search():
    _, x, p, _, ref, fills = _panel()
    x.iloc[:, 1] = -x.iloc[:, 0]
    x.iloc[:, 2] = p.iloc[:, 0]
    spec, audit = s._fit_a(x, ref, p, fills)
    assert spec["status"] == "READY" and audit["mature_fills"] == len(fills)
    assert spec["directions"][FACTORS[0]] == 1 and spec["directions"][FACTORS[1]] == -1
    assert audit["diagnostics"][FACTORS[0]]["positive_years"] == 6
    assert audit["diagnostics"][FACTORS[1]]["auc"] == 1.0
    assert audit["diagnostics"][FACTORS[2]]["max_abs_mean_spearman"] == pytest.approx(1.0)
    assert FACTORS[2] not in audit["selected"]
    assert len(audit["diagnostics"][FACTORS[0]]["correlations"]) == 14
    assert s._auc(pd.Series([1.0, 1.0]), pd.Series([True, False])) == 0.5
    assert s._auc(pd.Series([1.0, 1.0]), pd.Series([False, False])) is None
    json.dumps([spec, audit], allow_nan=False)


def test_smooth_keeps_first_rank_and_requires_every_factor_and_prior_maturity():
    dates, x, p, _, ref, _ = _panel()
    x.iloc[:, 1] = x.iloc[:, 0]
    plan = {"directions": {FACTORS[0]: 1, FACTORS[1]: 1}}
    base = s.top(ref)
    out = s._orders_a(x, plan, ref, p, dates)
    pd.testing.assert_frame_equal(out.iloc[::2], base.iloc[::2])
    pd.testing.assert_frame_equal(out.iloc[:120], base.iloc[:120])
    assert out.allocation_multiplier.lt(0.75).any()
    assert out.allocation_multiplier.min() >= 0.75 * 0.30 - 1e-12
    x.loc[x.index.get_level_values(1) == "I01", FACTORS[1]] = np.nan
    pd.testing.assert_frame_equal(s._orders_a(x, plan, ref, p, dates), base)
    pd.testing.assert_frame_equal(s._orders_a(x * np.nan, plan, ref, p, dates), base)
    late = p.copy()
    late[s.EXIT] = pd.NaT
    pd.testing.assert_frame_equal(s._orders_a(x, plan, ref, late, dates), base)


def test_no_later_label_or_feature_can_move_earlier_gate_and_cdf():
    dates, x, p, _, ref, _ = _panel(range(2018, 2026))
    plan = {"directions": {FACTORS[0]: 1}}
    baseline = s._orders_a(x, plan, ref, p, dates)
    date = x.index.get_level_values(0)
    cut = pd.Timestamp("2024-02-20")
    p.loc[date >= cut, s.Y] = 1.0
    p.loc[date >= cut, s.EXIT] = pd.NaT
    x.loc[date > cut] *= -1
    modified = s._orders_a(x, plan, ref, p, dates)
    keep = baseline.signal_date.le(cut)
    pd.testing.assert_frame_equal(modified[keep], baseline[keep], check_exact=True)
    assert not modified.equals(baseline)


def test_exact_stability_rule_and_grouped_draws():
    assert s._stable({"a": 80, "b": 81}) == ["b"]
    grp = np.repeat(np.arange(12), 20 * 3)
    seen = list(s._draws(grp))
    assert len(seen) == 100
    for take, again in zip(seen, s._draws(grp), strict=True):
        assert np.array_equal(take, again)
        assert take.sum() == len(grp) // 2
        assert ((take.reshape(12, -1).sum(axis=1) % 60) == 0).all()
    z, mu, scale = s._standardize(np.array([[1, np.nan], [np.nan, np.nan], [3, np.nan]]))
    assert np.isfinite(z).all() and (z[1] == 0).all()
    assert np.allclose(mu, [2, 0]) and scale[1] == 1


def test_fold_calibration_stability_and_oof_purge():
    dates, x, p, alpha, _, _ = _panel()
    delayed = p.index[:12]
    p.loc[delayed, s.EXIT] = pd.Timestamp("2019-01-01")
    specimen, info = s._fit_b(x, alpha, p, dates)
    assert info["status"] == "READY"
    assert FACTORS[0] in info["selected"]
    assert info["folds"]["2019"]["train_rows"] == 49 * 12
    assert all(r["max_exit"] < r["train_before"] for r in info["folds"].values())
    assert all(r["draws"] == 100 for r in info["folds"].values())
    model = json.loads(json.dumps(specimen, allow_nan=False))
    out = s._scores_b(x, model, alpha)
    assert out.iloc[:600].equals(alpha.iloc[:600])
    assert out.score.ne(alpha.score).any()
    assert (out.score - alpha.score).abs().max() <= 0.05 + 1e-12
    pd.testing.assert_frame_equal(s._scores_b(x * np.nan, model, alpha), alpha)
    future = x.index.get_level_values(0).year >= 2019
    p.loc[future, s.Y] *= -1
    p.loc[delayed, s.Y] = 999
    x.loc[future] *= 5
    score = s._indexed(alpha).score
    first, detail = s._fit_fold(s._percentiles(x), score, p, dates, pd.Timestamp("2019-01-01"))
    assert detail == info["folds"]["2019"]
    assert first == specimen["folds"]["2019"]
    # The learned composite before daily ranking is orthogonal to the original score in fit.
    keep = p[s.EXIT].lt(pd.Timestamp("2019-01-01"))
    z = (s._percentiles(x).loc[keep, first["selected"]].to_numpy() - first["center"]) / first[
        "scale"
    ]
    signal = z @ np.asarray(first["coefficients"]) + first["intercept"]
    b0, b1 = first["project"]
    orth = signal - b0 - b1 * score[keep].to_numpy()
    assert abs(np.dot(orth, score[keep].to_numpy())) < 1e-10
    assert abs(orth.mean()) < 1e-10


def test_apply_reuses_coefficients_recomputes_raw_and_omits_blocked(monkeypatch):
    dates, x, p, alpha, ref, _ = _panel(range(2018, 2026))
    train = x.index.get_level_values(0).year <= 2023
    b, _ = s._fit_b(x[train], alpha[train], p[train], dates[dates.year <= 2023])
    model = {
        "columns": FACTORS,
        s.A: {"status": "READY", "directions": {FACTORS[0]: 1}},
        s.B: b,
    }
    fake = {}

    def refresh():
        fake[s.MODEL] = json.dumps(model).encode()
        fake[s.AUDIT] = json.dumps(
            {"model_sha256": s.sha256(fake[s.MODEL]).hexdigest()}
        ).encode()

    refresh()
    monkeypatch.setattr(s, "_full_reference", lambda: ref)
    monkeypatch.setattr(s, "_full_state", lambda _: (p, dates))
    monkeypatch.setattr(
        s, "_full_risk", lambda _: lambda update: update.assign(allocation_multiplier=0.75)
    )
    monkeypatch.setattr(pd, "read_parquet", lambda path, columns: alpha[columns])
    monkeypatch.setattr(Path, "read_bytes", lambda path: fake[path.name])
    monkeypatch.setattr(s, "read", lambda path: json.loads(fake[path.name]))
    snapshot = dict(fake)
    base = s.top(ref)
    root = Path("synthetic")
    before = s.apply(x, root)
    assert set(before) == {s.A, s.B}
    zero = s.apply(x * np.nan, root, "ALLNAN")
    altered = s.apply(-x, root, "SHUFFLE")
    mod = x.copy()
    mod.loc[~train] *= -1
    later = s.apply(mod, root, "FUTURE")
    for code in before:
        pd.testing.assert_frame_equal(zero[code], base, check_exact=True)
        assert not altered[code].equals(before[code])
        assert not later[code].equals(before[code])
        dev = before[code].signal_date.le(s.dev.END)
        pd.testing.assert_frame_equal(later[code][dev], before[code][dev], check_exact=True)
    assert fake == snapshot
    with pytest.raises(ValueError, match="order"):
        s.apply(x.iloc[:, ::-1], root)
    model[s.B]["status"] = "BLOCKED"
    refresh()
    assert set(s.apply(x, root)) == {s.A}
    model[s.A]["status"] = "BLOCKED"
    refresh()
    assert s.apply(x, root) == {}
    fake[s.MODEL] += b" "
    with pytest.raises(ValueError, match="Changed"):
        s.apply(x, root)


def test_develop_rejects_late_or_duplicate_keys():
    _, x, *_ = _panel(sessions=1)
    pd.testing.assert_frame_equal(s._check(x, True), x)
    with pytest.raises(ValueError, match="clock"):
        s._check(x.rename(index={x.index[-1][0]: pd.Timestamp("2024-01-01")}), True)
    with pytest.raises(ValueError, match="Expected"):
        s._check(pd.concat([x, x]), True)
