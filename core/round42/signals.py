"""Fixed development selection and read-only order inference on the original R7 scores."""

from __future__ import annotations

import json
import re
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Ridge
from threadpoolctl import threadpool_limits

from core.round7.contract import FIVE_FEATURES
from core.round40.accounts import ordered, top
from core.round40.contract import ALPHA, ARCHIVE, COL, KEY, PANEL, RISK, read, require
from core.round40.external import _correlation
from core.round40.strategies import Risk
from core.round40.target import _history
from core.round41 import development as dev
from core.round41.experiment import adjust, rolling_percentile

DAY, ID = KEY
A = "R42_A_P2_SMOOTH_MULTI"
B = "R42_B_STABILITY_RESID"
EXIT = "actual_exit_date"
Y = "label_exit_rule_net"
MODEL = "ab_model.json"
AUDIT = "ab_diagnostics.json"
YEARS = range(2018, 2024)
SEED, DRAWS, BLOCK = 42042, 100, 20
FINAL = "frozen"


def _check(raw, development=False, columns=None):
    require(
        isinstance(raw.index, pd.MultiIndex)
        and list(raw.index.names) == KEY
        and raw.index.is_unique
        and not raw.index.to_frame(index=False).isna().any().any()
        and raw.columns.is_unique
        and raw.shape[1] == 13
        and all(isinstance(k, str) and re.fullmatch("[0-9a-f]{16}", k) for k in raw.columns),
        "Expected 13 unique signals and one row per (signal_date, instrument_id)",
    )
    if columns is not None:
        require(raw.columns.tolist() == columns, "Frozen signal order changed")
    days = raw.index.get_level_values(DAY)
    require(
        isinstance(days, pd.DatetimeIndex)
        and days.tz is None
        and days.equals(days.normalize())
        and days.min() >= dev.START
        and (not development or days.max() <= dev.END),
        "Invalid signal clock",
    )
    result = raw.astype(float)
    require(not np.isinf(result.to_numpy()).any(), "Infinite raw signal")
    return result.sort_index()


def _indexed(frame):
    return frame.set_index(KEY, verify_integrity=True).sort_index()


def _percentiles(raw):
    """A constant or single-observation column has no within-day ranking information."""
    g = raw.groupby(level=DAY)
    return g.rank(method="average", pct=True).where(g.transform("nunique").gt(1))


def _second(ref):
    pair = top(ref)
    return pair.loc[pair.groupby(DAY).cumcount().eq(1)].reset_index(drop=True)


def _auc(score, loss):
    """Across signal dates, one observation per actual second-place fill."""
    s = score.dropna()
    events = loss.reindex(s.index)
    require(events.notna().all(), "Missing event")
    bad = int(events.sum())
    good = len(events) - bad
    if min(bad, good) == 0:
        return None
    return float((s.rank(method="average")[events].sum() - bad * (bad + 1) / 2) / (bad * good))


def _mature(panel, cut):
    day = panel.index.get_level_values(DAY)
    return (day < cut) & panel[EXIT].gt(day) & panel[EXIT].lt(cut) & np.isfinite(panel[Y])


def _fit_a(raw, ref, panel, fills):
    # The original risk-adjusted cross-section sets the opportunity set. Do not
    # condition ranks or orders on future fills. Outcomes only enter selection.
    universe = _indexed(ref).index
    p = panel.reindex(universe)
    x = raw.reindex(universe)
    pct = _percentiles(x)
    pair = pd.MultiIndex.from_frame(_second(ref)[KEY])
    realized = _indexed(fills)
    realized = realized.loc[realized.index.isin(pair)]
    labels = panel.reindex(realized.index)
    require(
        _mature(labels, dev.END + pd.Timedelta(days=1)).all()
        and (labels[EXIT] == realized[EXIT]).all()
        and np.allclose(labels[Y], realized.ret, atol=1e-12, rtol=0),
        "Original second fills and matured panel disagree",
    )
    loss = realized.ret.lt(-0.05)
    mature = _mature(p, dev.END + pd.Timedelta(days=1))
    controls = p.loc[mature, list(FIVE_FEATURES)]
    dates = loss.index.get_level_values(DAY)
    diagnostics = {}
    directions = {}
    for name in raw:
        original = pct[name].reindex(loss.index)
        auc = _auc(original, loss)
        direction = -1 if auc is not None and auc < 0.5 else 1
        risk = original
        if direction < 0:
            # Reverse the actual ranks before retesting. With varying daily
            # breadth this is not numerically identical to 1 - original AUC.
            risk = (
                (-x[name])
                .groupby(level=DAY)
                .rank(pct=True)
                .where(pct[name].notna())
                .reindex(loss.index)
            )
        oriented = _auc(risk, loss)
        annual = {str(y): _auc(risk[dates.year == y], loss) for y in YEARS}
        positive = sum(v is not None and v > 0.5 for v in annual.values())
        corrs = {}
        valid_dates = {}
        for f in FIVE_FEATURES:
            frame = controls[[f]].assign(signal=x.loc[mature, name])
            values = _correlation(frame, f)
            corrs[f] = float(values.mean()) if len(values) else None
            valid_dates[f] = len(values)
        max_rho = max((abs(v) for v in corrs.values() if v is not None), default=None)
        independent = all(v is not None and abs(v) < 0.5 for v in corrs.values())
        accepted = independent and oriented is not None and oriented > 0.52 and positive >= 5
        if accepted:
            directions[name] = direction
        diagnostics[name] = {
            "direction": direction,
            "observed": int(risk.notna().sum()),
            "losses": int(loss[risk.notna()].sum()),
            "auc_original": auc,
            "auc": oriented,
            "annual_auc": annual,
            "positive_years": positive,
            "max_abs_mean_spearman": max_rho,
            "correlations": corrs,
            "correlation_days": valid_dates,
            "all_14_below_half": independent,
            "passed": accepted,
        }
    status = "READY" if directions else "BLOCKED"
    details = {
        "status": status,
        "selected": list(directions),
        "directions": directions,
        "second_orders": len(pair),
        "mature_fills": len(loss),
        "loss_events": int(loss.sum()),
        "discovery_replay": True,
        "diagnostics": diagnostics,
    }
    return {"status": status, "directions": directions}, details


def _orders_a(raw, spec, ref, panel, calendar):
    """Same frozen risk CDF and lagged 20-session gate as the original smooth policy."""
    signs = pd.Series(spec["directions"])
    universe = _indexed(ref).index
    rank = _percentiles(raw.reindex(universe)[signs.index].mul(signs, axis=1))
    risk = rank.mean(axis=1, skipna=False)
    runner = _second(ref)
    idx = pd.MultiIndex.from_frame(runner[KEY])
    runner["risk"] = risk.reindex(idx).to_numpy()
    runner[EXIT] = panel[EXIT].where(panel[EXIT].le(dev.END)).reindex(idx).to_numpy()
    runner["history_n"] = _history(runner.signal_date, runner.risk, runner[EXIT]).history_n
    pct = rolling_percentile(runner)
    state = dev.market_state(panel, pd.DatetimeIndex(calendar, name=DAY))
    gate = state.recent_high_turnover_net.reindex(runner.signal_date).lt(0).to_numpy()
    cut = np.where(gate & np.isfinite(pct), 0.7 * np.clip((pct - 0.75) / 0.25, 0.0, 1.0), 0.0)
    out = adjust(ref, pd.Series(1.0 - cut, index=idx))
    pd.testing.assert_frame_equal(
        out.groupby(DAY).head(1).reset_index(drop=True),
        top(ref).groupby(DAY).head(1).reset_index(drop=True),
        check_exact=True,
    )
    return out


def _line(x, y):
    design = np.column_stack([np.ones(len(x)), x])
    return np.linalg.lstsq(design, y, rcond=None)[0]


def _standardize(x):
    """Center observed values, replace missing values with that column's training mean."""
    finite = np.isfinite(x)
    n = finite.sum(axis=0)
    center = np.nansum(x, axis=0) / np.maximum(n, 1)
    z = np.where(finite, x - center, 0.0)
    scale = np.sqrt((z * z).mean(axis=0))
    scale = np.where(scale > 1e-12, scale, 1.0)
    return z / scale, center, scale


def _stable(frequencies):
    return [name for name, count in frequencies.items() if count > 0.8 * DRAWS]


def _draws(ids):
    """Sample complete, disjoint 20-session blocks, including a short final block."""
    blocks = np.unique(ids)
    rng = np.random.default_rng(SEED)
    for _ in range(DRAWS):
        selected = rng.choice(blocks, max(1, len(blocks) // 2), replace=False)
        yield np.isin(ids, selected)


def _fit_fold(pct, base, panel, calendar, cut):
    aligned = panel.reindex(base.index)
    mature = _mature(aligned, cut)
    usable = mature & pct.notna().any(axis=1)
    idx = base.index[usable]
    report = {
        "train_before": str(cut.date()),
        "mature_rows": int(mature.sum()),
        "train_rows": len(idx),
        "max_signal": None,
        "max_exit": None,
        "blocks": 0,
        "draws": 0,
        "selected": [],
        "counts": {c: 0 for c in pct},
    }
    if not len(idx):
        return None, report
    day = idx.get_level_values(DAY)
    pos = calendar.get_indexer(day)
    require((pos >= 0).all(), "Training signal off calendar")
    blocks = pos // BLOCK
    report.update(
        max_signal=str(day.max().date()),
        max_exit=str(aligned.loc[idx, EXIT].max().date()),
        blocks=len(np.unique(blocks)),
    )
    if report["blocks"] < 2:
        return None, report
    x = pct.loc[idx].to_numpy(float)
    y = aligned.loc[idx, Y].to_numpy(float)
    score = base.loc[idx].to_numpy(float)
    # Fit a return calibration with an intercept inside each training fold only.
    b0, b1 = _line(score, y)
    residual = y - b0 - b1 * score
    if residual.std() <= 1e-12:
        return None, report
    counts = np.zeros(len(pct.columns), dtype=int)
    for take in _draws(blocks):
        xx, _, _ = _standardize(x[take])
        yy = residual[take]
        report["draws"] += 1
        if yy.std() <= 1e-12:
            continue
        model = ElasticNet(
            alpha=0.03, l1_ratio=0.7, max_iter=10000, tol=1e-7, selection="cyclic"
        )
        model.fit(xx, (yy - yy.mean()) / yy.std())
        require(model.n_iter_ < 10000, "ElasticNet failed to converge")
        counts += model.coef_ != 0
    report["counts"] = {c: int(n) for c, n in zip(pct, counts, strict=True)}
    chosen = _stable(report["counts"])
    report["selected"] = chosen
    if not chosen:
        return None, report
    z, center, scale = _standardize(pct.loc[idx, chosen].to_numpy(float))
    ridge = Ridge(alpha=10.0, solver="svd").fit(z, residual)
    signal = ridge.predict(z)
    intercept, slope = _line(score, signal)
    spec = {
        "selected": chosen,
        "center": center.tolist(),
        "scale": scale.tolist(),
        "coefficients": ridge.coef_.tolist(),
        "intercept": float(ridge.intercept_),
        "calibration": [float(b0), float(b1)],
        "project": [float(intercept), float(slope)],
    }
    return spec, report


def _fit_b(raw, alpha, panel, calendar):
    score = _indexed(alpha).score
    x = _percentiles(raw.reindex(score.index))
    folds = {}
    reports = {}
    with threadpool_limits(limits=1):
        for name in [*map(str, range(2019, 2024)), FINAL]:
            cutoff = (
                pd.Timestamp(int(name), 1, 1)
                if name != FINAL
                else dev.END + pd.Timedelta(days=1)
            )
            folds[name], reports[name] = _fit_fold(x, score, panel, calendar, cutoff)
    selected = reports[FINAL]["selected"]
    status = "READY" if selected else "BLOCKED"
    return {"status": status, "folds": folds}, {
        "status": status,
        "selected": selected,
        "folds": reports,
    }


def _scores_b(raw, spec, alpha):
    score = _indexed(alpha).score
    pct = _percentiles(raw.reindex(score.index))
    changed = score.copy()
    years = score.index.get_level_values(DAY).year
    for name, model in spec["folds"].items():
        if model is None:
            continue
        subset = (years > dev.END.year) if name == FINAL else (years == int(name))
        cols = model["selected"]
        x = pct.loc[subset, cols].dropna(how="all")
        if x.empty:
            continue
        scaled = np.nan_to_num((x.to_numpy(float) - model["center"]) / model["scale"], nan=0.0)
        intercept, slope = model["project"]
        initial = score.loc[x.index]
        added = (scaled * np.asarray(model["coefficients"])).sum(axis=1) + model["intercept"]
        signal = pd.Series(
            added - intercept - slope * initial.to_numpy(), index=x.index, name="signal"
        )
        grouped = signal.groupby(level=DAY)
        # A day with no spread in the learned composite cannot move a slot.
        varied = grouped.transform("max") - grouped.transform("min") > 1e-12
        lifted = grouped.rank(method="average", pct=True)
        blended = 0.95 * initial + 0.05 * lifted
        changed.loc[blended.index[varied]] = blended.loc[varied]
    result = alpha.copy()
    result["score"] = changed.reindex(pd.MultiIndex.from_frame(alpha[KEY])).to_numpy()
    return result


def _write(path, payload):
    path.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def develop(raw, out: Path):
    """No data later than the development endpoint may enter either fit."""
    raw = _check(raw, development=True)
    p = dev.panel()
    ref = dev.original()
    alpha = dev.alpha_scores()
    fills = dev.window(ARCHIVE / "trades.parquet", EXIT, [*KEY, EXIT, "ret"])
    calendar = pd.DatetimeIndex(
        dev.window(ARCHIVE / "nav.parquet", "trade_date", ["trade_date"]).trade_date
    )
    require(calendar.is_unique and calendar.is_monotonic_increasing, "Development calendar")
    a, details_a = _fit_a(raw, ref, p, fills)
    b, details_b = _fit_b(raw, alpha, p, calendar)
    private = Path(out) / "private"
    private.mkdir(parents=True, exist_ok=True)
    path = private / MODEL
    _write(path, {"columns": list(raw), A: a, B: b})
    info = {A: details_a, B: details_b}
    _write(
        Path(out) / AUDIT,
        {"model_sha256": sha256(path.read_bytes()).hexdigest(), "plans": info},
    )
    return info


def _full_reference():
    return pd.read_parquet(RISK, columns=COL)


def _full_state(last):
    cols = ["trade_date", ID, "g0_turnover", EXIT, Y]
    panel = pd.read_parquet(
        PANEL,
        columns=cols,
        filters=[("trade_date", ">=", dev.START), ("trade_date", "<=", last)],
    )
    days = pd.read_parquet(ARCHIVE / "nav.parquet", columns=["trade_date"])
    return _indexed(panel.rename(columns={"trade_date": DAY})), pd.DatetimeIndex(
        days.trade_date
    )


def _full_risk(last):
    panel = pd.read_parquet(
        PANEL,
        columns=["trade_date", ID, "d1_open_gap", "label_reject_reason"],
        filters=[("trade_date", "<=", last)],
    )
    return Risk(panel.rename(columns={"trade_date": DAY}))


def apply(raw, out, mode="S0"):
    """Recompute signals from the given matrix for every replay, without refitting."""
    require(isinstance(mode, str) and mode, "Expected replay identifier")
    out = Path(out)
    path = out / "private" / MODEL
    verify = read(out / AUDIT)
    require(
        sha256(path.read_bytes()).hexdigest() == verify["model_sha256"], "Changed fitted model"
    )
    spec = read(path)
    raw = _check(raw, columns=spec["columns"])
    orders = {}
    if spec[A]["status"] == spec[B]["status"] == "BLOCKED":
        return orders
    ref = _full_reference()
    last = ref.signal_date.max()
    if spec[A]["status"] == "READY":
        panel, calendar = _full_state(last)
        orders[A] = _orders_a(raw, spec[A], ref, panel, calendar)
    if spec[B]["status"] == "READY":
        alpha = pd.read_parquet(ALPHA, columns=[*KEY, "score"])
        risk = _full_risk(alpha.signal_date.max())
        pd.testing.assert_frame_equal(ordered(risk(alpha)), ordered(ref), check_exact=True)
        orders[B] = top(risk(_scores_b(raw, spec[B], alpha)))
    if mode == "ALLNAN":
        for frame in orders.values():
            pd.testing.assert_frame_equal(frame, top(ref), check_exact=True)
    return orders
