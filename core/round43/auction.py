"""Development-only auction attribution and order controls for the original R7 tickets.

The strategy side consumes only timestamped, independently proven pre-match
observations. Realized auction prints have their own non-decision diagnostics.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from core.round40.accounts import top
from core.round40.contract import ARCHIVE, COL, KEY, PANEL, read, require
from core.round41.development import END, LAST_SIGNAL, START, original, window
from core.round42.registry import control_dir

A1 = "R43_A1_AUC_RANK2_GATE"
A2 = "R43_A2_AUC_DUAL_SIZING"
AMOUNT, EFF, CHANGE = "auc_amt_to_yest", "auc_gap_per_vol", "auc_920_925_chg"
FIELDS = [AMOUNT, EFF, CHANGE]
DAY, ID = KEY
NEXT = "next1_date"
TURN = "g0_turnover"
GAP = "d1_open_gap"
PROOF = "pre_match_proven"
GATE = "auction_gate.json"
WINDOW, WARMUP = 252, 60
ALL, HIT = "ALL_RANK2", "P2_HITS"


def _index(frame):
    return frame.set_index(KEY, verify_integrity=True)


def _prepare(features):
    """Keep explanatory prints physically separate from all decision inputs."""
    raw = features
    if not set(KEY).issubset(raw.columns) and isinstance(raw.index, pd.MultiIndex):
        raw = raw.reset_index()
    if DAY not in raw:
        raw = raw.rename(columns={"trade_date": DAY})
    x = _index(raw)
    signal = x.index.get_level_values(DAY)
    require(
        isinstance(signal, pd.DatetimeIndex)
        and signal.tz is None
        and signal.equals(signal.normalize())
        and not x.index.to_frame(index=False).isna().any().any()
        and signal.min() >= START
        and signal.max() <= LAST_SIGNAL
        and x[NEXT].gt(signal).all()
        and x[NEXT].le(END).all()
        and x[NEXT].dt.normalize().equals(x[NEXT]),
        "Invalid development date or key",
    )
    require(pd.api.types.is_bool_dtype(x[PROOF]), "Expected boolean timing evidence")
    deadline = x[NEXT] + pd.Timedelta("09:25:00")
    earliest = x[NEXT] + pd.Timedelta("09:15:00")
    decision = x[[NEXT]].copy()
    for field in FIELDS:
        stamp = pd.to_datetime(x[field + "_available_at"])
        # A stamp at the official time never proves queue priority on its own.
        proven = x[PROOF].fillna(False) & stamp.ge(earliest) & stamp.le(deadline)
        for clock in ("match_trade_time", "first_print_time"):
            if clock in x:
                print_time = pd.to_datetime(x[clock])
                proven &= print_time.isna() | stamp.lt(print_time)
        allowed = proven & np.isfinite(x[field])
        decision[field] = x[field].where(allowed)
    complete = decision[FIELDS].notna().all(axis=1)
    decision[GAP] = x[GAP].where(complete & np.isfinite(x[GAP]))
    return decision, x


def _reference(decision):
    selected = top(original())
    daily = window(
        PANEL,
        "trade_date",
        ["trade_date", ID, TURN, NEXT],
        hi=LAST_SIGNAL,
        extra=[(NEXT, "<=", END)],
    )
    obs = _index(daily.rename(columns={"trade_date": DAY}))
    keys = pd.MultiIndex.from_frame(selected[KEY])
    price_time = obs[NEXT].reindex(keys)
    require(
        price_time.notna().all() and price_time.eq(decision[NEXT].reindex(keys)).all(),
        "Auction clock differs from original entry schedule",
    )
    return selected, obs[TURN]


def _completed(ref, raw):
    # Reconstruct the original P2 hit set by comparing frozen order multipliers.
    historical = window(control_dir("P2_HALF") / "orders.parquet", DAY, COL, hi=LAST_SIGNAL)
    half = top(historical)
    pd.testing.assert_frame_equal(ref[KEY + ["score"]], half[KEY + ["score"]], check_exact=True)
    relative = half.allocation_multiplier / ref.allocation_multiplier
    second = ref.groupby(DAY).cumcount().eq(1)
    require(
        relative.isin([1.0, 0.5]).all() and relative[~second].eq(1.0).all(),
        "Invalid prior policy",
    )
    slots = ref.loc[second, KEY].assign(hit=relative[second].eq(0.5))
    trades = window(
        ARCHIVE / "trades.parquet",
        "actual_exit_date",
        [*KEY, "entry_date", "actual_exit_date", "ret"],
        extra=[(DAY, ">=", START), (DAY, "<=", LAST_SIGNAL)],
    )
    require(
        not trades.duplicated(KEY).any()
        and np.isfinite(trades.ret).all()
        and trades[DAY].lt(trades.entry_date).all()
        and trades.entry_date.lt(trades.actual_exit_date).all(),
        "Invalid realized account rows",
    )
    fills = _index(slots.merge(trades, on=KEY, validate="one_to_one"))
    require(fills.entry_date.eq(raw[NEXT].reindex(fills.index)).all(), "Fill clock")
    require(int(fills.hit.sum()) == 187, "Reference hits changed")
    if "original_hit" in raw:
        expected = raw.index[raw.original_hit.fillna(False)]
        require(
            expected.sort_values().equals(fills.index[fills.hit].sort_values()),
            "Prior hit keys disagree",
        )
    return fills[["ret", "hit"]]


def _holm(values):
    """Holm step-down over all six registered comparisons, including untestable slots."""
    p = np.asarray([1.0 if v is None else v for v in values])
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(
        1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    )
    return [None if v is None else float(adj) for v, adj in zip(values, adjusted, strict=True)]


def _summary(x, prefix):
    result = {prefix + "_n": len(x)}
    for name, stat in (
        ("mean", x.mean()),
        ("median", x.median()),
        ("p25", x.quantile(0.25)),
        ("p75", x.quantile(0.75)),
    ):
        result[prefix + "_" + name] = float(stat) if pd.notna(stat) else None
    return result


def _quintiles(sample, group):
    paired = sample[[EFF, "ret"]].dropna()
    # Empirical midranks preserve tied efficiencies. Empty buckets invalidate monotonicity.
    q = np.ceil(5 * paired[EFF].rank(method="average", pct=True)).astype(int)
    result = []
    for k in range(1, 6):
        block = paired[q.eq(k)]
        result.append(
            {
                "cohort": group,
                "quintile": k,
                "n": len(block),
                "mean_ret": float(block.ret.mean()) if len(block) else None,
                "median_ret": float(block.ret.median()) if len(block) else None,
                "median_efficiency": float(block[EFF].median()) if len(block) else None,
            }
        )
    return result


def _attribution(fills, observations):
    frame = fills.join(observations[FIELDS], validate="one_to_one").reset_index()
    tails, quintiles = [], []
    for group, part in ((ALL, frame), (HIT, frame.loc[frame.hit])):
        part = part.sort_values(["ret", *KEY], kind="stable")
        n = len(part) // 5
        require(n > 0, "Insufficient original trades")
        quintiles.extend(_quintiles(part, group))
        for field in FIELDS:
            # Freeze tail membership before omitting missing observations.
            low = part[field].iloc[:n].dropna()
            high = part[field].iloc[-n:].dropna()
            row = {
                "cohort": group,
                "feature": field,
                "trades": len(part),
                "tail_size": n,
                "observed": int(part[field].count()),
                **_summary(high, "winner"),
                **_summary(low, "loser"),
                "u": None,
                "p_raw": None,
                "winner_superiority": None,
            }
            if len(low) and len(high):
                u, p = mannwhitneyu(
                    high, low, alternative="two-sided", method="asymptotic", use_continuity=True
                )
                row.update(
                    u=float(u),
                    p_raw=float(p),
                    winner_superiority=float(u / (len(low) * len(high))),
                )
            tails.append(row)
    require(len(tails) == 6, "Unexpected multiplicity")
    for row, adj in zip(tails, _holm([r["p_raw"] for r in tails]), strict=True):
        row["p_holm"] = adj
    return tails, quintiles


def _eligibility(tails, quintiles):
    (efficiency,) = [x for x in tails if x["cohort"] == ALL and x["feature"] == EFF]
    means = [x["mean_ret"] for x in quintiles if x["cohort"] == ALL]
    monotone = (
        len(means) == 5
        and all(v is not None for v in means)
        and bool((np.diff(means) > 0).all())
    )
    p = efficiency["p_holm"]
    directional = p is not None and efficiency["winner_median"] > efficiency["loser_median"]
    return {
        "eligible": bool(p is not None and p < 0.05 and monotone and directional),
        "p_holm": p,
        "higher_winner_efficiency": directional if p is not None else None,
        "strictly_increasing": monotone if all(v is not None for v in means) else None,
    }


def _percentiles(values):
    """Prior 252 orders in the same slot, never the current observation."""
    values = np.asarray(values, dtype=float)
    output = np.full(values.shape, np.nan)
    for i in range(WARMUP, len(values)):
        x = values[i]
        if not np.isfinite(x):
            continue
        history = values[max(i - WINDOW, 0) : i]
        history = history[np.isfinite(history)]
        if len(history) >= WARMUP:
            output[i] = ((history < x).sum() + 0.5 * (history == x).sum()) / len(history)
    return output


def _high(p):
    return np.clip((p - 0.75) / 0.25, 0.0, 1.0)


def _ticket_plans(ref, decision, turnover, dual):
    keys = pd.MultiIndex.from_frame(ref[KEY])
    current = decision.reindex(keys).copy()
    current[TURN] = turnover.reindex(keys)
    slot = ref.groupby(DAY).cumcount().to_numpy()
    require(
        (slot <= 1).all() and ref.signal_date.is_monotonic_increasing,
        "Invalid reference ordering",
    )
    sizes = {A1: np.ones(len(ref))}
    if dual:
        sizes[A2] = np.ones(len(ref))
    for pos in (0, 1):
        if pos == 0 and not dual:
            continue
        indices = np.flatnonzero(slot == pos)
        x = current.iloc[indices]
        ready = np.isfinite(x[[*FIELDS, GAP]].to_numpy(float)).all(axis=1)
        if not ready.any():
            continue
        eff = _percentiles(x[EFF])
        gap = x[GAP].to_numpy(float)
        if pos == 1:
            amount, change, turn = (_percentiles(x[f]) for f in [AMOUNT, CHANGE, TURN])
            danger = np.maximum.reduce(
                [
                    _high(1 - eff),
                    _high(amount) * (gap <= 0),
                    _high(1 - change) * (x[CHANGE].to_numpy() < 0),
                ]
            )
            cut = 0.5 * _high(turn) * danger
            sizes[A1][indices] = np.where(ready & np.isfinite(cut), 1.0 - cut, 1.0)
        if dual:
            cut = 0.5 * (gap < 0) * np.clip((0.1 - eff) / 0.1, 0.0, 1.0)
            sizes[A2][indices] = np.where(ready & np.isfinite(cut), 1.0 - cut, 1.0)
    result = {}
    for code, weights in sizes.items():
        require(((weights >= 0.5) & (weights <= 1)).all(), "Out-of-range scale")
        out = ref[COL].copy()
        out["allocation_multiplier"] = out.allocation_multiplier * weights
        if code == A1:
            pd.testing.assert_frame_equal(
                out.loc[slot == 0], ref.loc[slot == 0], check_exact=True
            )
        result[code] = out
    return result


def _table(out, prefix, tail, quintiles):
    for name, rows in [("tails", tail), ("quintiles", quintiles)]:
        pd.DataFrame(rows).to_csv(
            out / f"auction_{prefix}_{name}.csv", index=False, na_rep="NA"
        )


def develop(features, out: Path):
    decision, raw = _prepare(features)
    ref, turnover = _reference(decision)
    fills = _completed(ref, raw)
    formal, bins = _attribution(fills, decision)
    gate = _eligibility(formal, bins)
    plans = _ticket_plans(ref, decision, turnover, gate["eligible"])
    sizes = {}
    for code, frame in plans.items():
        changed = int(frame.allocation_multiplier.lt(ref.allocation_multiplier).sum())
        sizes[code] = {
            "status": "READY" if changed else "FALLBACK_R7",
            "reduced_orders": changed,
        }
    if not gate["eligible"]:
        sizes[A2] = {"status": "STOPPED_AT_DEV", "reduced_orders": 0}
    sizes[A2].update(gate)
    sizes[A1]["proven_complete_rows"] = int(decision[[*FIELDS, GAP]].notna().all(axis=1).sum())
    # Fix decisions before constructing the separate, non-executable attribution.
    out = Path(out)
    (out / GATE).write_text(
        json.dumps(sizes, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    _table(out, "decision", formal, bins)
    posthoc = raw[FIELDS].where(np.isfinite(raw[FIELDS]))
    _table(out, "posthoc", *_attribution(fills, posthoc))
    return sizes


def orders(features, out: Path):
    """Replay development tickets without opening any realized return or post-hoc table."""
    gate = read(Path(out) / GATE)
    decision, _ = _prepare(features)
    ref, turnover = _reference(decision)
    result = _ticket_plans(ref, decision, turnover, gate[A2]["eligible"])
    for code, frame in result.items():
        changed = int(frame.allocation_multiplier.lt(ref.allocation_multiplier).sum())
        require(changed == gate[code]["reduced_orders"], "Development policy changed")
        if not changed:
            pd.testing.assert_frame_equal(frame, ref, check_exact=True)
    return result
