"""Second-place interventions. Outcome joins are isolated from order generation."""

from __future__ import annotations

import numpy as np
import pandas as pd

DAY = "signal_date"
NAME = "instrument_id"
KEY = [DAY, NAME]
ORDER = KEY + ["score", "allocation_multiplier"]
FACTORS = ["c5647e97", "295ee002"]
DEV_START = pd.Timestamp("2018-01-02")
DEV_END = pd.Timestamp("2023-12-29")
HOLD_START = pd.Timestamp("2024-01-01")
WARMUP, WINDOW = 60, 252
RULES = {"P2_HALF": ("q75", "trigger_half"), "P2_SKIP": ("q80", "trigger_skip")}


def _keys(frame):
    out = frame.copy()
    if out[KEY].isna().any().any():
        raise ValueError("Missing signal key")
    out[DAY] = pd.to_datetime(out[DAY])
    if out[DAY].dt.tz is not None or not out[DAY].equals(out[DAY].dt.normalize()):
        raise ValueError("Expected local signal dates")
    out[NAME] = out[NAME].astype(str)
    return out.set_index(KEY, verify_integrity=True)


def _indexed(frame):
    if not isinstance(frame.index, pd.MultiIndex) or list(frame.index.names) != KEY:
        raise ValueError("Inputs must be indexed by signal_date and instrument_id")
    return _keys(frame.reset_index())


def _history(days, values, exits):
    """Eligibility by as-of maturity, recency by signal date. Never expose current exits."""
    d = days.to_numpy(dtype="datetime64[ns]")
    r = values.to_numpy(dtype=float)
    m = exits.to_numpy(dtype="datetime64[ns]")
    dev = (
        (d >= DEV_START.to_datetime64())
        & (d <= DEV_END.to_datetime64())
        & (m > d)
        & (m <= DEV_END.to_datetime64())
        & np.isfinite(r)
    )
    stamps = np.full((len(d), 3), np.datetime64("NaT"), dtype="datetime64[ns]")
    quantiles = np.full((len(d), 2), np.nan)
    counts = np.zeros(len(d), dtype=np.int64)
    for i, day in enumerate(d):
        idx = np.flatnonzero(dev & (d < day) & (m < day))[-WINDOW:]
        counts[i] = len(idx)
        if len(idx):
            stamps[i] = d[idx[0]], d[idx[-1]], m[idx].max()
        if len(idx) >= WARMUP:
            quantiles[i] = np.quantile(r[idx], [0.75, 0.80], method="linear")
    result = pd.DataFrame(
        stamps, columns=["history_start", "history_end", "latest_maturity"], index=days.index
    )
    result["history_n"] = counts
    result[["q75", "q80"]] = quantiles
    return result


def target_orders(
    reference: pd.DataFrame, risk: pd.DataFrame, maturity: pd.Series
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Apply independent 75th/80th-percentile rules to the original runner-up only.

    Rank the two observed inputs separately in the entire reference cross-section.
    Missing risk prevents intervention. Maturity affects future reference windows
    only, never eligibility for today's order.
    """
    ref = _keys(reference[ORDER])
    if (
        not np.isfinite(ref.to_numpy(dtype=float)).all()
        or not ref.allocation_multiplier.between(0, 1, inclusive="right").all()
    ):
        raise ValueError("Invalid clean reference scores or allocations")
    field = _indexed(risk[FACTORS]).reindex(ref.index).astype(float)
    field = field.where(np.isfinite(field))
    ranks = field.groupby(level=DAY).rank(ascending=False, method="average", pct=True)
    valid = ranks.mean(axis=1, skipna=False)
    exits = _indexed(maturity.rename("exit_date").to_frame()).exit_date
    exits = pd.to_datetime(exits)
    if exits.dt.tz is not None:
        raise ValueError("Maturity must be a local date")
    ranked = ref.reset_index().sort_values(
        [DAY, "score", NAME], ascending=[True, False, True], kind="stable", ignore_index=True
    )
    position = ranked.groupby(DAY, sort=False).cumcount()
    top = ranked.loc[position.lt(2)].copy()
    second = ranked.loc[position.eq(1)].copy()
    keys = pd.MultiIndex.from_frame(second[KEY])
    for name in FACTORS:
        second["rank_" + name] = ranks[name].reindex(keys).to_numpy()
    second["risk"] = valid.reindex(keys).to_numpy()
    maturity_by_day = pd.Series(exits.reindex(keys).to_numpy(), index=second.index)
    audit = second.join(_history(second[DAY], second.risk, maturity_by_day))
    audit["ready"] = audit.risk.notna() & audit.history_n.ge(WARMUP)
    result = {}
    for code, (cut, flag) in RULES.items():
        audit[flag] = audit.ready & audit.risk.gt(audit[cut])
        hits = audit.index[audit[flag]]
        out = top.copy()
        if code == "P2_HALF":
            out["allocation_multiplier"] = out.allocation_multiplier.astype(float)
            out.loc[hits, "allocation_multiplier"] *= 0.5
        else:
            out = out.drop(index=hits)
        result[code] = out[ORDER].reset_index(drop=True)
    return result, audit.reset_index(drop=True)


def _summary(series):
    if not len(series):
        return {"mean_ret": None, "median_ret": None, "win_rate": None, "loss_below_5pct": None}
    return {
        "mean_ret": float(series.mean()),
        "median_ret": float(series.median()),
        "win_rate": float(series.gt(0).mean()),
        "loss_below_5pct": float(series.lt(-0.05).mean()),
    }


def interception_report(audit: pd.DataFrame, trades: pd.DataFrame) -> list[dict]:
    """Descriptive only. Results refer to original S0 fills, never simulated savings.

    A trigger is a signaled Rank2 order. An affected trade is a trigger with
    a completed original trade on the same signal date and instrument. The
    comparison group is all other completed original Rank2 trades in the period.
    """
    filled = _keys(trades[KEY + ["ret"]])
    if not np.isfinite(filled.ret.to_numpy(dtype=float)).all():
        raise ValueError("Missing realized baseline return")
    second = _keys(audit)
    if not second.index.get_level_values(DAY).is_unique:
        raise ValueError("Expected one reference runner-up per date")
    joined = second.join(filled, how="left", validate="one_to_one").reset_index()
    periods = {
        "full": joined,
        "dev": joined[joined[DAY].between(DEV_START, DEV_END)],
        "holdout": joined[joined[DAY].ge(HOLD_START)],
    }
    rows = []
    for code, (_, flag) in RULES.items():
        for period, frame in periods.items():
            hit = frame[flag]
            outcomes = frame.loc[hit, "ret"].dropna()
            other = frame.loc[~hit, "ret"].dropna()
            comp = _summary(other)
            rows.append(
                {
                    "code": code,
                    "period": period,
                    "rank2_orders": len(frame),
                    "risk_observed": int(frame.risk.notna().sum()),
                    "ready_orders": int(frame.ready.sum()),
                    "triggered": int(hit.sum()),
                    "affected_trades": len(outcomes),
                    "unfilled_triggers": int(hit.sum()) - len(outcomes),
                    **_summary(outcomes),
                    "baseline_rank2_trades": int(frame.ret.notna().sum()),
                    "other_mean_ret": comp["mean_ret"],
                    "other_win_rate": comp["win_rate"],
                }
            )
    return rows
