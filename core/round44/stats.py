"""Paired inference on independent native phase books and annual cash resets.

All rates are fractions. Positive max_dd is a loss magnitude. The reference and
all strategies use the very same return rows and circular-block draw starts.
No model, ordering rule or execution decision is made in this module.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from core.round27.io import write_json, write_text

REF, INITIAL = "R7_REF", 300_000.
PRIMARY = ("stage1", "stage2")
PERIODS = {"stage1": (2018, 2025), "stage2": (2026, 2026),
           "dev": (2018, 2023), "holdout": (2024, 2025)}
FEES = ("S0", "S1", "S2", "S3")
BLOCK, DRAWS, SEED = 20, 5000, 44017
TIE = 1.e-11
ANNUAL = math.sqrt(252)
END = pd.Timestamp("2026-07-24")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def holm(pvalues, total):
    """Unobserved hypotheses receive p=1. Include them without dummy rows."""
    p = np.asarray(pvalues, dtype=float)
    _check(p.ndim == 1 and total >= len(p) and np.isfinite(p).all()
           and ((0 <= p) & (p <= 1)).all(), "Invalid Holm family")
    index = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[index] = np.minimum(1., np.maximum.accumulate(p[index] * (total - np.arange(len(p)))))
    return adjusted


def hac_right(x, lag=BLOCK):
    """One-sided mean paired log growth test using Bartlett HAC long-run variance."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    _check(n >= lag + 2 and np.isfinite(x).all(), "Insufficient HAC observations")
    residual = x - x.mean()
    variance = residual @ residual / n
    for k in range(1, lag + 1):
        variance += 2 * (1 - k/(lag + 1)) * (residual[k:] @ residual[:-k]) / n
    if variance <= 0 or np.ptp(x) == 0:
        return 1.
    return float(norm.sf(x.mean() / math.sqrt(variance/n)))


def _daily_sr(x):
    sd = np.std(x, ddof=1)
    return float(np.mean(x) / sd) if sd > 0 and np.ptp(x) > 0 else np.nan


def dsr(values, dispersion, trials):
    """Approximate absolute Sharpe deflation. No excess-return claim is implied."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    _check(n > 3 and np.isfinite(x).all() and np.isfinite(dispersion)
           and dispersion >= 0 and trials >= 1, "Invalid DSR input")
    sigma = max(dispersion, 1 / math.sqrt(n-1))
    threshold = sigma * ((1-np.euler_gamma)*norm.isf(1/trials)
                         + np.euler_gamma*norm.isf(math.exp(-1)/trials)) if trials > 1 else 0.
    sr = _daily_sr(x)
    asymmetry = float(skew(x, bias=False)) if np.isfinite(sr) else np.nan
    pearson = float(kurtosis(x, fisher=False, bias=False)) if np.isfinite(sr) else np.nan
    variance = (1 - asymmetry*sr + (pearson-1)*sr**2/4) / (n-1)
    se = math.sqrt(variance) if variance > 0 else np.nan
    return {"daily_sr": sr, "skew": asymmetry, "pearson_kurtosis": pearson,
            "sr_standard_error": se, "dispersion": dispersion, "deflation_sd": sigma,
            "benchmark_daily_sr": threshold, "dsr_trials": trials,
            "dsr": float(norm.cdf((sr-threshold)/se)) if se > 0 else np.nan}


def _block_sums(x, length):
    window = np.concatenate([x, x[:length-1]], axis=0)
    total = np.vstack([np.zeros((1, x.shape[1])), window.cumsum(axis=0)])
    return total[length:] - total[:-length]


def _draws(values, *, draws=DRAWS, block=BLOCK, seed=SEED):
    """Return daily log differences and annualized Sharpe differences vs column zero."""
    x = np.asarray(values, dtype=float)
    n, m = x.shape
    _check(0 < block <= n and draws > 0 and np.isfinite(x).all() and (x > -1).all(),
           "Invalid paired sample")
    steps, tail = divmod(n, block)
    log = np.log1p(x)
    stats = np.column_stack((x, x*x, log-log[:, :1]))
    full = _block_sums(stats, block)
    partial = _block_sums(stats, tail) if tail else None
    delta = np.empty((draws, m))
    growth = np.empty_like(delta)
    rng = np.random.default_rng(seed)
    for start in range(0, draws, 96):
        count = min(96, draws-start)
        positions = rng.integers(n, size=(count, steps+bool(tail)))
        totals = full[positions[:, :steps]].sum(axis=1)
        if tail:
            totals += partial[positions[:, -1]]
        s, q, ld = np.split(totals, 3, axis=1)
        variance = np.maximum(0, (q-s*s/n)/(n-1))
        stable = variance > np.finfo(float).eps * (np.abs(q) + np.abs(s*s/n))
        ratio = np.divide(s*(ANNUAL/n), np.sqrt(variance),
                          out=np.full_like(variance, np.nan), where=stable)
        delta[start:start+count] = ratio-ratio[:, :1]
        growth[start:start+count] = ld/n
    return growth, delta


def _interval(values):
    finite = values[np.isfinite(values)]
    return np.quantile(finite, [.025, .975]) if len(finite) else (np.nan, np.nan)


def _sharpe_test(draws, point):
    """Centered right-tail bootstrap. Undefined replicates count against rejection."""
    if not np.isfinite(point):
        return 1.
    hit = (~np.isfinite(draws)) | (draws - point >= point)
    return float((1 + hit.sum()) / (1 + len(draws)))


def paired(matrix, family_size):
    _check(matrix.columns[0] == REF and matrix.columns.is_unique, "Missing paired reference")
    x = matrix.to_numpy(dtype=float)
    growth, delta = _draws(x)
    sr = np.array([_daily_sr(col) for col in x.T])
    good = sr[np.isfinite(sr)]
    dispersion = float(np.std(good, ddof=1)) if len(good) > 1 else 0.
    results = []
    for j, code in enumerate(matrix.columns):
        differences = np.log1p(x[:, j])-np.log1p(x[:, 0])
        point = (sr[j]-sr[0])*ANNUAL
        lo, hi = _interval(growth[:, j]*10000)
        low_sr, high_sr = _interval(delta[:, j])
        results.append({
            "code": code, "block": BLOCK, "draws": DRAWS, "seed": SEED,
            "log_bp_day": differences.mean()*10000, "log_ci_low": lo, "log_ci_high": hi,
            "p_raw": hac_right(differences) if j else np.nan,
            "delta_sharpe_low": low_sr, "delta_sharpe_high": high_sr,
            "sharpe_valid_draws": int(np.isfinite(delta[:, j]).sum()),
            "p_sharpe": _sharpe_test(delta[:, j], point) if j else np.nan,
            **dsr(x[:, j], dispersion, family_size),
        })
    return pd.DataFrame(results)


def _validate(day, expected):
    dates = pd.DatetimeIndex(day.trade_date)
    _check(len(dates) > 1 and dates.is_unique and dates.is_monotonic_increasing and dates.equals(expected),
           "Account calendars differ")
    asset = day.total_asset.to_numpy(float)
    _check(asset[0] == INITIAL and np.isfinite(asset).all() and (asset > 0).all(),
           "Missing independent cash reset")
    np.testing.assert_array_equal(day.daily_return.to_numpy(), asset/np.r_[INITIAL, asset[:-1]]-1)
    counts = day[["trades", "wins"]].to_numpy(float)
    _check(np.isfinite(counts).all() and (counts >= 0).all() and (counts == counts.astype(int)).all()
           and (counts[:, 0] >= counts[:, 1]).all(), "Invalid exit counts")


def _accounts(main, shuffle, family_size):
    codes = [REF, *sorted({key[0] for key in main} - {REF})]
    _check(isinstance(family_size, (int, np.integer)) and family_size >= max(1, len(codes)-1),
           "Trial register smaller than the observed family")
    stages = [*PRIMARY, *(f"reset_{year}" for year in range(2018, 2026))]
    expected = {(code, stage, fee) for code in codes for stage in stages
                for fee in (FEES if stage in PRIMARY else ("S0",))}
    _check(set(main) == expected, "Incomplete main accounts")
    _check(set(shuffle) == {(code, stage, "S0") for code in codes for stage in PRIMARY},
           "Incomplete placebo accounts")
    calendars = {stage: pd.DatetimeIndex(main[REF, stage, "S0"].trade_date) for stage in PRIMARY}
    for stage, dates in calendars.items():
        first, last = PERIODS[stage]
        _check(set(dates.year) == set(range(first, last+1)), "Incorrect phase period")
    _check(calendars["stage2"].max() == END, "Incorrect final date")
    for year in range(2018, 2026):
        dates = calendars["stage1"]
        calendars[f"reset_{year}"] = dates[dates.year == year]
    for design in (main, shuffle):
        for (_, stage, _), daily in design.items():
            _validate(daily, calendars[stage])
    for stage in PRIMARY:
        pd.testing.assert_frame_equal(main[REF, stage, "S0"].reset_index(drop=True),
                                      shuffle[REF, stage, "S0"].reset_index(drop=True), check_exact=True)
    return codes


def _slice(frame, first, last):
    years = frame.trade_date.dt.year.to_numpy()
    selected = np.flatnonzero((years >= first) & (years <= last))
    _check(len(selected) >= 2, "Empty period")
    pos = selected[0]
    piece = frame.iloc[selected]
    opening = float(frame.total_asset.iloc[pos-1]) if pos else INITIAL
    anchor = frame.trade_date.iloc[max(0, pos-1)]
    days = (piece.trade_date.iloc[-1]-anchor).days
    nav = piece.total_asset.to_numpy(float)
    x = piece.daily_return.to_numpy(float)
    ratio = nav[-1]/opening
    np.testing.assert_allclose(np.exp(np.log1p(x).sum()), ratio, rtol=1e-10)
    peak = np.maximum.accumulate(np.r_[opening, nav])[1:]
    wins, trades = int(piece.wins.sum()), int(piece.trades.sum())
    values = {"n": len(piece), "start": piece.trade_date.iloc[0].date().isoformat(),
              "end": piece.trade_date.iloc[-1].date().isoformat(), "start_nav": opening,
              "nav": nav[-1], "net_return": ratio-1, "cagr": ratio**(365.25/days)-1,
              "sharpe": _daily_sr(x)*ANNUAL, "max_dd": np.max(1-nav/peak),
              "trades": trades, "wins": wins, "win_rate": wins/trades if trades else np.nan}
    return values, x


def _comparison(ledger, codes, stage, fee, span):
    rows, series = [], {}
    for code in codes:
        metrics, x = _slice(ledger[code, stage, fee], *span)
        if code == REF:
            ref = metrics
        deltas = {"delta_"+field: metrics[field]-ref[field] for field in
                  ("cagr", "sharpe", "max_dd", "win_rate", "trades")}
        rows.append({"code": code, "fee": fee, **metrics, **deltas, "ref_return": ref["net_return"],
                     "delta_return": metrics["net_return"]-ref["net_return"]})
        series[code] = x
    return pd.DataFrame(rows), pd.DataFrame(series)


def _annual(ledger, codes, *, reset):
    rows = []
    for year in range(2018, 2027):
        stage = "stage2" if year == 2026 else (f"reset_{year}" if reset else "stage1")
        for fee in (("S0",) if reset else FEES):
            table, _ = _comparison(ledger, codes, stage, fee, (year, year))
            rows.append(table.assign(year=year, is_partial=year == 2026,
                                     outcome=np.select([table.delta_return > TIE, table.delta_return < -TIE],
                                                       ["W", "L"], default="T")))
    return pd.concat(rows, ignore_index=True)


def _adjust(table, family_size):
    active = table.period.isin(PRIMARY) & table.code.ne(REF)
    table["holm_size"] = np.where(active, 2*family_size, np.nan)
    for source, target in (("p_raw", "p_holm"), ("p_sharpe", "p_sharpe_holm")):
        table[target] = np.nan
        table.loc[active, target] = holm(table.loc[active, source], 2*family_size)
    return table


def run(main, shuffle, out, family_size):
    """Export aggregate results only. family_size counts preregistered designs once."""
    codes = _accounts(main, shuffle, family_size)
    resets = _annual(main, codes, reset=True)
    yearly = _annual(main, codes, reset=False)
    metrics, tests, controls = [], [], []
    for period, span in PERIODS.items():
        stage = period if period in PRIMARY else "stage1"
        observed = resets.loc[resets.year.between(*span)]
        outcomes = pd.crosstab(observed.code, observed.outcome)
        outcomes = outcomes.reindex(columns=["W", "L", "T"], fill_value=0)
        outcomes.columns = ["reset_wins", "reset_losses", "reset_ties"]
        for fee in FEES:
            report, x = _comparison(main, codes, stage, fee, span)
            report["period"] = period
            if fee == "S0":
                report = report.join(outcomes, on="code")
                tests.append(report.merge(paired(x, family_size), on="code", validate="one_to_one"))
                placebo, _ = _comparison(shuffle, codes, stage, fee, span)
                placebo["period"] = period
                for field in ("net_return", "sharpe", "cagr"):
                    placebo["main_minus_shuffle_"+field] = report[field]-placebo[field]
                controls.append(placebo)
            metrics.append(report)
    exports = {"metrics": pd.concat(metrics, ignore_index=True), "resets": resets,
               "yearly": yearly, "paired": _adjust(pd.concat(tests, ignore_index=True), family_size),
               "placebo": pd.concat(controls, ignore_index=True)}
    for name, table in exports.items():
        write_text(Path(out)/(name+".csv"), table.to_csv(index=False))
    write_json(Path(out)/"stats_method.json", {
        "periods": PERIODS, "partial_year_end": str(END.date()), "family_size": int(family_size),
        "untested_per_phase_assigned_one": int(family_size)-len(codes)+1,
        "holm_size_each_endpoint": 2*int(family_size),
        "primary": "One-sided Bartlett HAC(20) test of mean daily log growth difference above zero.",
        "supplement": "Right-tail centered bootstrap of annual Sharpe difference with add-one correction. Undefined draws count against rejection.",
        "holm": "Joint across both S0 phase tests. Separate family for each endpoint. No adjusted claim on nested slices.",
        "sampling": {"scheme": "paired circular blocks", "sessions": BLOCK, "draws": DRAWS, "seed": SEED,
                     "interval": "95% equal-tailed percentiles", "minimum_p_sharpe": 1/(DRAWS+1),
                     "minimum_p_sharpe_holm": min(1., 2*int(family_size)/(DRAWS+1))},
        "dsr": "Absolute daily Sharpe adjusted for skew and Pearson kurtosis. Approximate independent-trial threshold using family_size and within-period S0 sample dispersion including R7, floored at one null standard error. It does not test outperformance.",
        "metrics": "R38 reported Sharpe includes day one at zero for cash starts. Calendar-day CAGR uses 365.25. Carry slices retain the first daily return and start at previous close. Positive max_dd is loss magnitude. Exit-day wins count strictly positive closed net P&L.",
        "resets": "S0 independent cash starts. The partial year uses stage two. Ties within 1e-11 absolute return.",
    })
    return exports
