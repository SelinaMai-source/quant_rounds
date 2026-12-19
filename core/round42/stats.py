"""Frozen comparisons of native accounts and monthly capital allocations.

The capital allocations compound end-of-day marks. They do not simulate a shared
order book. Counts and trade win rates use component exits without de-duplication.
"""

from __future__ import annotations

import itertools
import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import kurtosis, norm, skew

from core.round40.stats import (
    BLOCK,
    DRAWS,
    INITIAL,
    PERIODS,
    REF,
    SCENARIOS,
    SLEEVE,
    check,
    describe,
    paired,
    validate_nav,
)

SEED = 42017
TRIALS = 160 + 78 + 8
FEE = 10 / 10_000
A = "R42_A_P2_SMOOTH_MULTI"
B = "R42_B_STABILITY_RESID"
MIXES = {"R42_C_80_20": 0.8, "R42_C_70_30": 0.7}
REFERENCES = (REF, "P2_HALF", "P2_SMOOTH")
CONTROLS = ("SHUFFLE", "ALLNAN")


def capital_mix(a: pd.Series, b: pd.Series, weight_a: float):
    """Reset at prior closing marks, charging the net transfer once before returns."""
    validate_nav(a)
    validate_nav(b)
    check(a.index.equals(b.index) and 0 < weight_a < 1, "Bad allocation inputs")
    prices = np.column_stack([a, b])
    starts = np.flatnonzero(np.diff(a.index.to_period("M").asi8)) + 1
    target = np.array([weight_a, 1 - weight_a])
    nav = np.empty(len(a))
    prior = weight_a
    ledger = []
    for lo, hi in itertools.pairwise(np.r_[0, starts, len(a)]):
        base = max(lo - 1, 0)
        capital = float(nav[base]) if lo else INITIAL
        drift = abs(prior - weight_a)
        # Round-off alone is not a transfer.
        transfer = 0.0 if drift < 1e-15 else capital * drift
        fee = FEE * transfer
        legs = (prices[lo:hi] / prices[base]) * target * (capital - fee)
        nav[lo:hi] = legs.sum(axis=1)
        end = float(legs[-1, 0] / nav[hi - 1])
        ledger.append(
            {
                "reset_date": str(a.index[lo].date()),
                "prior_weight_a": prior,
                "target_weight_a": weight_a,
                "target_weight_b": 1 - weight_a,
                "end_weight_a": end,
                "rebalance_fraction": transfer / capital,
                "pre_reset_nav": capital,
                "transfer": transfer,
                "fee": fee,
                "trading_dates": int(hi - lo),
            }
        )
        prior = end
    if a.equals(b):
        np.testing.assert_allclose(nav, prices[:, 0], rtol=1e-12, atol=0)
        nav = prices[:, 0].copy()
    nav[0] = INITIAL
    result = pd.Series(nav, index=a.index)
    validate_nav(result)
    return result, ledger


def _read(folder, calendar, *, cash=False):
    frame = pd.read_parquet(folder / "nav.parquet", columns=["trade_date", "total_asset"])
    nav = pd.Series(
        frame.total_asset.to_numpy(dtype=float), index=pd.DatetimeIndex(frame.trade_date)
    )
    validate_nav(nav)
    if calendar is not None:
        check(nav.index.equals(calendar), "Unpaired trading days")
    else:
        check(
            nav.index[0] == pd.Timestamp(PERIODS["full"][0])
            and nav.index[-1] == pd.Timestamp(PERIODS["full"][1])
            and len(nav) == 2076
            and nav.index[1456] == pd.Timestamp(PERIODS["dev"][1]),
            "Reference dates do not cover the frozen windows",
        )
    if cash:
        check(
            nav.eq(INITIAL).all()
            and pq.ParquetFile(folder / "trades.parquet").metadata.num_rows == 0,
            "Cash control contains activity",
        )
        return nav, pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    trades = pd.read_parquet(folder / "trades.parquet", columns=["actual_exit_date", "ret"])
    realized = pd.Series(
        trades.ret.to_numpy(dtype=float), index=pd.DatetimeIndex(trades.actual_exit_date)
    )
    check(
        len(realized) > 0
        and realized.index.isin(nav.index).all()
        and np.isfinite(realized).all(),
        "Bad trade exits",
    )
    return nav, realized


def _books(root):
    books, blocked, resets = {}, [], []
    calendar = None
    for code in (*REFERENCES, A, B, SLEEVE):
        if code in (A, B) and not (root / code).exists():
            blocked.append(code)
            continue
        scenarios = SCENARIOS if code in REFERENCES else (*SCENARIOS, *CONTROLS)
        for scenario in scenarios:
            folder = root / code / scenario
            nav, exits = _read(folder, calendar, cash=(code, scenario) == (SLEEVE, "ALLNAN"))
            if code in (A, B) and scenario == "ALLNAN":
                baseline, original = books[REF, "S0"]
                check(
                    np.allclose(nav, baseline, rtol=0, atol=1e-6)
                    and exits.sort_index().equals(original.sort_index()),
                    f"ALLNAN differs from reference for {code}",
                )
            calendar = nav.index
            books[code, scenario] = nav, exits
    for code, weight in MIXES.items():
        for scenario in (*SCENARIOS, *CONTROLS):
            main = scenario if scenario in SCENARIOS else "S0"
            a, x = books[REF, main]
            b, y = books[SLEEVE, scenario]
            nav, ledger = capital_mix(a, b, weight)
            books[code, scenario] = nav, pd.concat([x, y]).sort_index()
            resets.extend({"code": code, "scenario": scenario, **row} for row in ledger)
    return books, blocked, resets


def dsr(daily, dispersion):
    """Daily units, Pearson kurtosis, finite-sample floor and fixed search count."""
    x = np.asarray(daily, dtype=float)
    n = len(x)
    check(
        n > 3
        and np.isfinite(x).all()
        and x.std(ddof=1) > 0
        and math.isfinite(dispersion)
        and dispersion >= 0,
        "Invalid DSR inputs",
    )
    sr = float(x.mean() / x.std(ddof=1))
    asymmetry = float(skew(x, bias=False))
    pearson = float(kurtosis(x, fisher=False, bias=False))
    variance = (1 - asymmetry * sr + (pearson - 1) * sr**2 / 4) / (n - 1)
    check(variance > 0 and math.isfinite(variance), "Invalid Sharpe variance")
    sigma = max(dispersion, 1 / math.sqrt(n - 1))
    threshold = float(
        sigma
        * (
            (1 - np.euler_gamma) * norm.isf(1 / TRIALS)
            + np.euler_gamma * norm.isf(math.exp(-1) / TRIALS)
        )
    )
    return {
        "daily_sr": sr,
        "skew": asymmetry,
        "pearson_kurtosis": pearson,
        "sr_standard_error": math.sqrt(variance),
        "development_daily_sr_std": dispersion,
        "deflation_std_246": sigma,
        "benchmark_daily_sr_246": threshold,
        "dsr_246": float(norm.cdf((sr - threshold) / math.sqrt(variance))),
    }


def _measure(books):
    rows, daily = {}, {}
    for (code, scenario), (nav, trades) in books.items():
        for period, bounds in PERIODS.items():
            key = code, scenario, period
            if (code, scenario) == (SLEEVE, "ALLNAN"):
                # Keep observations and dates aligned. Sharpe, win rate and DSR
                # are undefined for a constant cash account with zero trades.
                ref = rows[REF, "S0", period]
                obs = {
                    k: ref[k]
                    for k in ("first_market_date", "start_nav_date", "end_date", "n_obs")
                }
                obs.update(
                    nav_start=INITIAL,
                    nav_end=INITIAL,
                    total_return=0.0,
                    cagr=0.0,
                    sharpe=None,
                    max_drawdown=0.0,
                    completed_trades=0,
                    trade_win_rate=None,
                    outside_gain=0.0,
                )
                daily[key] = daily[REF, "S0", period] * 0
            else:
                obs, daily[key] = describe(nav, trades, *bounds)
            rows[key] = {"code": code, "scenario": scenario, "period": period, **obs}

    ratios = [
        x.mean() / x.std(ddof=1) for (_, s, p), x in daily.items() if s == "S0" and p == "dev"
    ]
    dispersion = float(np.std(ratios, ddof=1))
    for (code, scenario, period), obs in rows.items():
        base = rows[REF, scenario if scenario in SCENARIOS else "S0", period]
        for name in (
            "sharpe",
            "cagr",
            "max_drawdown",
            "outside_gain",
            "trade_win_rate",
            "completed_trades",
        ):
            obs[f"delta_{name}"] = obs[name] - base[name] if obs[name] is not None else None
        obs["nav_relative_gain"] = (1 + obs["total_return"]) / (1 + base["total_return"]) - 1
        if obs["sharpe"] is not None:
            obs.update(dsr(daily[code, scenario, period], dispersion))
        if scenario in CONTROLS:
            actual = rows[code, "S0", period]
            obs["s0_minus_control_cagr"] = actual["cagr"] - obs["cagr"]
            obs["s0_minus_control_sharpe"] = (
                actual["sharpe"] - obs["sharpe"] if obs["sharpe"] is not None else None
            )
            obs["control_type"] = (
                "permutation"
                if scenario == "SHUFFLE"
                else "cash"
                if code == SLEEVE
                else "reference_and_cash"
                if code in MIXES
                else "reference"
            )
    return rows, daily, dispersion


def _annual(books, rows, daily):
    yearly = []
    annual = {
        k[:2]: (1 + x).groupby(x.index.year).prod() - 1
        for k, x in daily.items()
        if k[2] == "full"
    }
    for code, scenario in books:
        full, dev, hold = (rows[code, scenario, p] for p in PERIODS)
        check(
            dev["nav_end"] == hold["nav_start"]
            and dev["n_obs"] + hold["n_obs"] == full["n_obs"]
            and dev["completed_trades"] + hold["completed_trades"] == full["completed_trades"],
            "Period boundary changed",
        )
        returns = annual[code, scenario]
        ref = annual[REF, scenario if scenario in SCENARIOS else "S0"]
        for period, (start, end) in PERIODS.items():
            section = returns.loc[int(start[:4]) : int(end[:4])]
            check(
                len(section) == int(end[:4]) - int(start[:4]) + 1
                and math.isclose(
                    (1 + section).prod() - 1,
                    rows[code, scenario, period]["total_return"],
                    abs_tol=1e-10,
                    rel_tol=1e-12,
                ),
                "Period return mismatch",
            )
        for year, gain in returns.items():
            yearly.append(
                {
                    "code": code,
                    "scenario": scenario,
                    "year": int(year),
                    "return": float(gain),
                    "return_delta": float(gain - ref.at[year]),
                    "win": bool(gain > ref.at[year]),
                }
            )
    return yearly


def _paired(codes, rows, daily):
    ci, correlations = [], []
    for period in PERIODS:
        frame = pd.DataFrame({code: daily[code, "S0", period] for code in codes})
        for row in paired(frame, block=BLOCK, draws=DRAWS, seed=SEED):
            obs = rows[row["code"], "S0", period]
            check(
                abs(row["sharpe_delta"] - obs["delta_sharpe"]) < 1e-11
                and row["sharpe_delta_valid"] == DRAWS,
                "Invalid paired result",
            )
            ci.append({"period": period, **row})
        corr = frame.corr(method="pearson")
        for x, y in itertools.combinations(codes, 2):
            correlations.append(
                {
                    "period": period,
                    "code_a": x,
                    "code_b": y,
                    "n_obs": len(frame),
                    "pearson": float(corr.at[x, y]),
                }
            )
    return ci, correlations


def verdict(code, rows):
    full, hold = rows[code, "S0", "full"], rows[code, "S0", "holdout"]
    economic = {
        "sharpe": full["delta_sharpe"] >= 0.05,
        "cagr": full["delta_cagr"] >= 0.01,
        "drawdown": full["delta_max_drawdown"] >= -0.02,
        "nav": full["nav_relative_gain"] >= 0.01,
        "outside": full["delta_outside_gain"] > 0,
    }
    stress = {}
    for scenario in SCENARIOS[1:]:
        row = rows[code, scenario, "full"]
        stress[scenario] = (
            row["delta_sharpe"] > 0
            and row["delta_cagr"] > 0
            and row["delta_max_drawdown"] >= -0.02
        )
    gates = {
        "economic": all(economic.values()),
        "holdout": hold["delta_sharpe"] > 0 and hold["delta_cagr"] > 0,
        "stress": all(stress.values()),
        "dsr": full["dsr_246"] >= 0.95,
    }
    return {
        "status": "PASS" if all(gates.values()) else "FAIL",
        "gates": gates,
        "economic": economic,
        "stress": stress,
        "failed": [k for k, v in gates.items() if not v],
        "failed_economic": [k for k, v in economic.items() if not v],
        "failed_stress": [k for k, v in stress.items() if not v],
    }


def run(out: Path) -> dict:
    """Read the fixed accounts once and write aggregate diagnostics only."""
    books, blocked, resets = _books(out / "private" / "accounts")
    codes = [code for code, scenario in books if scenario == "S0"]
    rows, daily, dispersion = _measure(books)
    yearly = _annual(books, rows, daily)
    ci, correlations = _paired(codes, rows, daily)
    designs, ready, stress = {}, [], []
    for code in codes:
        development = [
            y
            for y in yearly
            if y["code"] == code and y["scenario"] == "S0" and 2018 <= y["year"] <= 2023
        ]
        item = {p: rows[code, "S0", p] for p in PERIODS}
        item.update(verdict(code, rows))
        item.update(
            dev_year_wins=sum(r["win"] for r in development),
            dev_years=len(development),
            paired={x["period"]: x for x in ci if x["code"] == code},
        )
        if code in REFERENCES or code == SLEEVE:
            item["status"] = "REFERENCE" if code == REF else "DIAGNOSTIC"
        elif item["status"] == "PASS":
            ready.append(code)
        if code not in REFERENCES:
            item["controls"] = {s: rows[code, s, "full"] for s in CONTROLS}
        if code in MIXES:
            log = [r for r in resets if r["code"] == code and r["scenario"] == "S0"]
            item.update(
                weight_ref=MIXES[code],
                rebalance_fee=sum(r["fee"] for r in log),
                transfer=sum(r["transfer"] for r in log),
                rebalance_count=len(log) - 1,
            )
        designs[code] = item
        for s in SCENARIOS[1:]:
            stress.append({**rows[code, s, "full"], "pass": item["stress"][s]})
    for code in blocked:
        designs[code] = {"status": "BLOCKED", "reason": "No native account supplied"}
    result = {
        "baseline": REF,
        "decision": "V1_CANDIDATE_READY_FOR_REVIEW" if ready else "KEEP_BASELINE_V1",
        "ready_for_review": ready,
        "blocked": blocked,
        "designs": designs,
        "trials": TRIALS,
        "development_daily_sr_std": dispersion,
        "dispersion_codes": codes,
        "bootstrap": {"block": BLOCK, "draws": DRAWS, "seed": SEED},
        "transfer_bps": 10,
        "periods": PERIODS,
        "tables_sha256": {},
        "AUTO_PROMOTE": False,
        "PRODUCTION_CONFIG_CHANGED": False,
    }
    tables = {
        "metrics": [r for r in rows.values() if r["scenario"] in SCENARIOS],
        "controls": [r for r in rows.values() if r["scenario"] in CONTROLS],
        "yearly": yearly,
        "paired": ci,
        "correlations": correlations,
        "stress": stress,
        "rebalance": resets,
    }
    json.dumps(result, allow_nan=False)
    for name, data in tables.items():
        path = out / f"{name}.csv"
        pd.DataFrame(data).to_csv(path, index=False)
        result["tables_sha256"][path.name] = sha256(path.read_bytes()).hexdigest()
    return result
