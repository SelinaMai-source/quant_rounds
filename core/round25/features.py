"""Ranks use the observable same-session candidate set, not eventual training survivors."""

import numpy as np
import pandas as pd

from .common import PRIV
from .data import basic_panel

RACE = [
    "fb_close_seal_streak_norm",
    "h1_last15m_volume_ratio",
    "h4_large_net_to_turnover",
    "d1_open_gap",
]


def build_features(p, e, h):
    """D is signal date. A return first enters the daily state on its actual observation date."""
    session = p.index.get_level_values("trade_date")
    x = pd.DataFrame(index=p.index)
    for field in RACE:
        g = p[field].groupby(level="trade_date")
        x["race_rank_" + field] = g.rank(pct=True)
        # Count ties, so tied winners do not get artificial positive margins.
        ranked = g.rank(method="first", ascending=False)
        second = p[field].where(ranked.eq(2)).groupby(level="trade_date").transform("max")
        x["race_margin_" + field] = p[field] - second
    state = h.copy().sort_index()
    assert state.index.is_monotonic_increasing and state.index.is_unique
    counts = p.groupby(level="trade_date").size().reindex(state.index, fill_value=0)
    state["crowding"] = counts.rolling(20, min_periods=20).rank(pct=True)
    # Every session here is an actual exchange session. All cohort statistics
    # are aggregated at maturity rather than the original event date.
    state["conversions"] = e.close_limit.astype(float).groupby(e.entry).mean()
    realized = p.label_e2_net.where(e.tradable & p.next2_date.notna())
    state["net"] = realized.groupby(p.next2_date).mean()
    state["crash"] = realized.lt(-0.05).where(realized.notna()).groupby(p.next2_date).mean()
    lag = state.shift(1).reindex(session)
    lag.index = p.index
    x = x.join(lag.add_prefix("regime_"))
    x["regime_gap_loss"] = p.d1_open_gap * lag.crash
    x["regime_seal_streak_conversion"] = p.fb_close_seal_streak_norm * lag.conversions
    gap = p.d1_open_gap.clip(lower=0)
    for field in ("ind_seal_rate_excess", "g0_turnover"):
        x["trap_" + field] = gap * (1 - p[field].groupby(level="trade_date").rank(pct=True))
    return x.astype(float).replace([np.inf, -np.inf], np.nan)


def matrices():
    p = basic_panel("five_candidate")
    events = pd.read_parquet(PRIV / "market.parquet").reindex(p.index)
    assert events.tradable.notna().all()
    heights = pd.read_parquet(PRIV / "height.parquet")
    x = build_features(p, events, heights)
    return p, events, x
