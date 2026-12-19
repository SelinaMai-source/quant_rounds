"""Apply exactly two registered policies and one diagnostic, with no search loop."""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.round7.risk import auction_and_style, compute_daily_allocations, score_top2_days
from core.round40.accounts import ordered, top
from core.round40.contract import (
    COL,
    KEY,
    MARKET_CONTEXT,
    PANEL,
    RISK,
    ROOT,
    digest,
    read,
    require,
    save,
)

from .development import (
    DAY,
    END,
    LAST_SIGNAL,
    OUT,
    PRIVATE,
    alpha_scores,
    original,
    panel,
    window,
)
from .forensics import augment
from .margin import PARAMS, ROUNDS, residual
from .native import execute


def verify():
    spec = read(OUT / "frozen_manifest.json")
    for key, root in [("evidence", OUT), ("inputs", PRIVATE), ("frozen_code", ROOT)]:
        for name, expected in spec[key].items():
            require(digest(root / name) == expected, "Source mismatch " + name)
    require(
        spec["margin"]["params"] == PARAMS and spec["margin"]["rounds"] == ROUNDS,
        "Model configuration",
    )
    return spec


def rolling_percentile(frame):
    # Interpolate the inverse of the piecewise linear quantile function.
    # Tied values receive the midpoint of their probability interval.
    d = frame.signal_date.to_numpy(dtype="datetime64[ns]")
    exit_day = frame.actual_exit_date.to_numpy(dtype="datetime64[ns]")
    values = frame.risk.to_numpy(dtype=float)
    require(
        frame.signal_date.is_monotonic_increasing and frame.signal_date.is_unique,
        "Runner up dates",
    )
    pos = np.full(len(frame), np.nan)
    for i, t in enumerate(d):
        use = (d < t) & (exit_day < t) & (exit_day > d) & np.isfinite(values)
        prior = values[use][-252:]
        require(len(prior) == frame.history_n.iat[i], "Prior sample count")
        if len(prior) < 60 or not np.isfinite(values[i]):
            continue
        unique, freq = np.unique(prior, return_counts=True)
        start = freq.cumsum() - freq
        q = (start + (freq - 1) / 2) / (len(prior) - 1)
        pos[i] = np.interp(values[i], unique, q, left=0.0, right=1.0)
    return pos


def policy(f):
    late = f.ind_seal_time_rank.gt(0.5)
    weak = f.ind_d1_gap_excess.fillna(f.d1_open_gap).le(0)
    supply = f.chip_overhang_60d.gt(0.5)
    extended = f.d1_open_gap.ge(0.07)
    eligible = f.trigger_half & (extended | (late & (weak | supply)))
    pct = rolling_percentile(f)
    gate = f.recent_high_turnover_net.lt(0).to_numpy()
    cut = np.where(gate & np.isfinite(pct), 0.7 * np.clip((pct - 0.75) / 0.25, 0.0, 1.0), 0.0)
    return pd.DataFrame(
        {
            "P2_HALF": np.where(f.trigger_half, 0.5, 1.0),
            "P2_COND": np.where(eligible, 0.5, 1.0),
            "P2_SMOOTH": 1.0 - cut,
            "percentile": pct,
            "gate": gate,
            "weak": weak,
            "late": late,
            "supply": supply,
            "extended": extended,
        },
        index=f.index,
    )


def adjust(ref, weights):
    selected = top(ref)
    idx = pd.MultiIndex.from_frame(selected[KEY])
    m = weights.reindex(idx).fillna(1.0).to_numpy()
    slot = selected.groupby(DAY).cumcount()
    require(
        np.all((m >= 0.30 - 1e-12) & (m <= 1)) and (m[slot.eq(0)] == 1).all(),
        "Forbidden first slot change",
    )
    require(idx[slot.eq(1)].equals(weights.index), "No unrelated slots allowed")
    selected["allocation_multiplier"] *= m
    return selected


def risk_replay(alpha, updated):
    # Original clean risk uses the full prior warm-up. Never pull future quotes for it.
    p = window(
        PANEL,
        "trade_date",
        ["trade_date", "instrument_id", "d1_open_gap", "label_reject_reason"],
        lo=pd.Timestamp("2013-01-01"),
        hi=LAST_SIGNAL,
        extra=[("next1_date", "<=", END)],
    ).rename(columns={"trade_date": DAY})
    market = window(
        MARKET_CONTEXT,
        "trade_date",
        ["trade_date", "market_up_ratio", "market_limit_count"],
        lo=pd.Timestamp("2013-01-01"),
        hi=LAST_SIGNAL,
    )
    shared = auction_and_style(p)
    rules = read(RISK.with_name("report.json"))["rules"]
    limits = (rules["style_low_threshold"], rules["auction_high_threshold"])

    def apply(frame):
        raw = score_top2_days(frame, None, shared_scores=shared)
        states, _ = compute_daily_allocations(raw, market, frozen_thresholds=limits)
        active = states.loc[states.allocation_multiplier.gt(0), [DAY, "allocation_multiplier"]]
        return ordered(frame.merge(active, on=DAY, validate="many_to_one")[COL])

    pd.testing.assert_frame_equal(apply(alpha), ordered(original()), check_exact=True)
    return top(apply(updated))


def build():
    spec = verify()
    features = augment()
    f = (
        pd.read_parquet(PRIVATE / "second.parquet")
        .set_index(KEY, verify_integrity=True)
        .join(features, validate="one_to_one")
        .reset_index()
    )
    cols = [
        *KEY,
        "actual_exit_date",
        "risk",
        "history_n",
        "trigger_half",
        "d1_open_gap",
        "ind_seal_time_rank",
        "ind_d1_gap_excess",
        "chip_overhang_60d",
        "recent_high_turnover_net",
    ]
    actions = policy(f[cols])
    # Validate temporal invariance on perturbed later observations, excluding outcomes from policy inputs.
    alt = f[cols].copy()
    late = alt.signal_date.ge("2022-01-01")
    alt.loc[late, "risk"] = 1 - alt.loc[late, "risk"]
    alt.loc[late, "actual_exit_date"] = pd.NaT
    same_prefix = alt.loc[~late]
    pd.testing.assert_frame_equal(policy(same_prefix), actions.loc[~late], check_exact=True)
    orders = {"R7_REF": top(original())}
    for name in ["P2_HALF", "P2_COND", "P2_SMOOTH"]:
        orders[name] = adjust(
            orders["R7_REF"], actions[name].set_axis(pd.MultiIndex.from_frame(f[KEY]))
        )
    pd.testing.assert_frame_equal(
        orders["P2_HALF"], top(pd.read_parquet(PRIVATE / "half.parquet")), check_exact=True
    )
    f[KEY + ["ret", "buy_cost", "trigger_half", "entry_date"]].join(actions).to_parquet(
        PRIVATE / "actions.parquet", index=False
    )
    alpha = alpha_scores()
    signal = features[spec["margin"]["features"]]
    t = panel()[["actual_exit_date", "label_exit_rule_net"]]
    predicted, folds = residual(alpha, signal, t)
    save(OUT / "margin_folds.json", folds)
    orders["MARGIN"] = risk_replay(alpha, predicted)
    baseline = orders["R7_REF"].groupby(DAY).instrument_id.agg(tuple)
    summary = []
    for code, frame in orders.items():
        picks = frame.groupby(DAY).instrument_id.agg(tuple)
        days = baseline.index.intersection(picks.index)
        both = list(zip(baseline.loc[days], picks.loc[days], strict=True))
        summary.append(
            {
                "code": code,
                "common_days": len(days),
                "new_days": len(picks) - len(days),
                "removed_days": len(baseline) - len(days),
                "different_top2": sum(x != y for x, y in both),
                "different_first": sum(x[0] != y[0] for x, y in both),
            }
        )
    pd.DataFrame(summary).to_csv(OUT / "ordering.csv", index=False)
    return orders


if __name__ == "__main__":
    registered = build()
    print("Frozen orders verified", list(registered), flush=True)
    execute(registered)
    verify()
