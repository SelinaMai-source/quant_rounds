"""Three fixed formulas on exchange sessions, with explicit reasons for missing input."""

import numpy as np
import pandas as pd

TICK_TOL = 0.00500001
ADJ_STEP_TOL = 0.003
KEYS = ["trade_date", "instrument_id"]


def weights(turnover):
    """Newest-to-oldest survival, including exact zero and complete replacement."""
    rev = np.asarray(turnover, dtype=float)[::-1]
    survival = np.cumprod(1 - rev)
    return (rev * np.r_[1.0, survival[:-1]])[::-1], float(survival[-1])


def normal_band(instrument, dates, pre_close, limit_up, limit_down, st):
    """Confirm the statutory regime against both point-in-time price bounds."""
    dates = np.asarray(dates, dtype="datetime64[D]")
    symbol, exchange = instrument.split(".")
    chinext = exchange == "XSHE" and symbol.startswith(("300", "301"))
    star = exchange == "XSHG" and symbol.startswith(("688", "689"))
    if exchange == "XBEI":
        regime = np.full(len(dates), .30)
    elif star:
        regime = np.full(len(dates), .20)
    else:
        growth_reform = chinext & (dates >= np.datetime64("2020-08-24"))
        regime = np.where(growth_reform, .20, np.where(st, .05, .10))
        # The registered Shanghai/Shenzhen main-board ST band is 10% from 6 July 2026.
        main_st_reform = (not chinext) & (dates >= np.datetime64("2026-07-06"))
        regime = np.where(main_st_reform, .10, regime)
    def agrees(band):
        with np.errstate(invalid="ignore"):
            return ((pre_close > 0) & (limit_up > pre_close) & (limit_down < pre_close)
                    & (limit_down > 0)
                    & (np.abs(limit_up - pre_close * (1 + band)) <= TICK_TOL)
                    & (np.abs(limit_down - pre_close * (1 - band)) <= TICK_TOL))
    # Daily exchange limit prices also identify a contemporaneous risk warning
    # when the historic ST event table has no same-day announcement timestamp.
    standard_stock = (exchange in {"XSHG", "XSHE"}) and not star
    flexible = standard_stock & ~(chinext & (dates >= np.datetime64("2020-08-24")))
    return np.where(agrees(regime), regime,
                    np.where(flexible & agrees(.05), .05,
                             np.where(flexible & agrees(.10), .10, np.nan)))


def compute_instrument(bars, events, instrument, list_date, actions, st_events):
    """Compute event values from sequential daily rows inclusive of explicit halts."""
    dates = bars.index
    size = len(bars)
    get = lambda name: bars[name].to_numpy(dtype=float, na_value=np.nan)
    o, h, lo, c, p = (get(k) for k in ["open", "high", "low", "close", "pre_close"])
    v, a, adj, shares = (get(k) for k in ["volume", "amount", "adjustment_factor", "circulating_shares"])
    up, dn, paused = (get(k) for k in ["limit_up", "limit_down", "paused"])
    prior_c = np.r_[np.nan, c[:-1]]
    prior_adj = np.r_[np.nan, adj[:-1]]
    active_action = dates.isin(actions)
    st = np.zeros(size, dtype=bool)
    for start, stop in st_events:
        st |= (dates >= start) & (dates <= stop)
    with np.errstate(divide="ignore", invalid="ignore"):
        vwap = a / v
        ratio = adj / prior_adj
        reference_ratio = prior_c / p
        adjusted_open_ret = o * adj / (prior_c * prior_adj) - 1
        q = v / shares
        f2 = (c * v - a) / (shares * c)
    adj_valid = np.isfinite(adj) & (adj > 0)
    adj_step = (adj_valid & np.r_[False, adj_valid[:-1]]
                & (np.isclose(ratio, reference_ratio, rtol=ADJ_STEP_TOL, atol=0)
                   | (np.isclose(ratio, 1, rtol=1e-7, atol=0))
                   | (active_action & ~np.isfinite(reference_ratio))))
    # Changes require their contemporaneous ex-reference evidence; unchanged
    # factors across a reference price jump are invalid for the overnight leg.
    risk_band = normal_band(instrument, dates, p, up, dn, st)
    known_bounds = np.isfinite(up) & np.isfinite(dn) & (dn > 0) & (up >= dn)
    touched = ((h >= up - TICK_TOL) | (lo <= dn + TICK_TOL))
    prior_valid = np.r_[False, (paused[:-1] == 0) & known_bounds[:-1] & ~touched[:-1]
                        & np.isfinite(h[:-1]) & np.isfinite(lo[:-1])]
    valid_on = ((paused == 0) & prior_valid & (o > 0) & (prior_c > 0)
                & (p > 0) & adj_step
                & np.isclose(ratio, reference_ratio, rtol=ADJ_STEP_TOL, atol=0))
    valid_vwap = ((paused == 0) & (v > 0) & (a > 0) & (lo > 0) & (h >= lo)
                  & np.isfinite(vwap) & (vwap >= lo - TICK_TOL) & (vwap <= h + TICK_TOL))
    valid_shares = np.isfinite(shares) & (shares > 0)
    f2_valid = valid_vwap & valid_shares & (c > 0)
    verified_pause = (paused == 1) & (v == 0) & (a == 0)
    usable_cost = verified_pause | (valid_vwap & valid_shares & adj_valid)
    turnover = np.where(verified_pause, 0.0, np.minimum(q, 1.0))
    listed = dates.searchsorted(list_date) if pd.notna(list_date) else len(dates)
    observed = dates.searchsorted(events)
    records = []
    for pos in observed:
        row = {
            "trade_date": dates[pos], "instrument_id": instrument,
            "pre_event_cto20": np.nan, "f1_valid_sessions": 0, "f1_status": "FORMULA_UNDEFINED",
            "t1_profit_supply": float(f2[pos]) if f2_valid[pos] else np.nan,
            "f2_status": "OK" if f2_valid[pos] else ("SHARES_NOT_KNOWN" if not valid_shares[pos] else "INVALID_OHLC_VWAP"),
            "overhead_cost_mass": np.nan, "f3_residual": np.nan, "f3_q_over_one": 0,
            "f3_status": "SHORT_LISTING_HISTORY", "turnover_raw": q[pos] if valid_shares[pos] else np.nan,
            "vwap_to_close": vwap[pos] / c[pos] - 1 if valid_vwap[pos] and c[pos] > 0 else np.nan,
        }
        if pos >= 21:
            look = slice(pos - 20, pos)
            eligible = valid_on[look]
            row["f1_valid_sessions"] = int(eligible.sum())
            if eligible.sum() >= 15:
                row["pre_event_cto20"] = float(adjusted_open_ret[look][eligible].mean())
                row["f1_status"] = "OK"
            else:
                row["f1_status"] = "INSUFFICIENT_VALID_SESSIONS"
        oldest = pos - 251
        if oldest >= listed:
            look = slice(oldest, pos + 1)
            row["f3_q_over_one"] = int((q[look] > 1).sum())
            if not np.isfinite(risk_band[pos]) or not (c[pos] > 0):
                row["f3_status"] = "UNVERIFIED_LIMIT_REGIME"
            elif not usable_cost[look].all():
                row["f3_status"] = "MISSING_OR_INVALID_WINDOW_INPUT"
            elif not adj_step[oldest + 1: pos + 1].all():
                row["f3_status"] = "UNVERIFIED_ADJUSTMENT_STEP"
            else:
                w, residual = weights(turnover[look])
                row["f3_residual"] = residual
                if w.sum() > 0:
                    prices = vwap[look] * adj[look] / adj[pos]
                    in_band = (prices > c[pos]) & (prices <= c[pos] * (1 + risk_band[pos]))
                    row["overhead_cost_mass"] = float(w[in_band].sum() / w.sum())
                    row["f3_status"] = "OK"
                else:
                    row["f3_status"] = "ZERO_COST_WEIGHT"
        records.append(row)
    mismatch = (adj_valid & np.r_[False, adj_valid[:-1]] & ~np.isclose(ratio, 1, rtol=1e-7, atol=0))
    observed_action = mismatch & active_action
    adjustment_audit = {
        "multiplier_changes": int(mismatch.sum()),
        "changes_with_known_action": int(observed_action.sum()),
        "changes_validated": int((mismatch & adj_step).sum()),
        "known_changes_validated": int((observed_action & adj_step).sum()),
    }
    return records, adjustment_audit
