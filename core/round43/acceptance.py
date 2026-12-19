"""Conditional historical acceptance for previously admitted independent sleeves.

Only the frozen reference and explicitly eligible books are read. Capital mixes
use monthly marks, one-way transfer fees and unweighted component exit counts.
"""

from __future__ import annotations

import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from core.round40.stats import (
    BLOCK,
    DRAWS,
    INITIAL,
    PERIODS,
    REF,
    SCENARIOS,
    check,
    describe,
    paired,
)
from core.round42 import stats as prior

B1 = "R43_B1_LONG_DROP5"
B2 = "R43_B2_HEDGED_DROP5"
PAIRS = {
    "R43_C_80_20": ("CASH_80_20", 0.8),
    "R43_C_70_30": ("CASH_70_30", 0.7),
}
CONTROLS = ("ALLNAN", "SHUFFLE", "FUTURE")
TRIALS = 9
SEED = 43017
CUT = pd.Timestamp("2024-12-31")


def _eligible(eligible):
    check(
        isinstance(eligible, list)
        and eligible
        and len(set(eligible)) == len(eligible)
        and set(eligible) <= {B1, B2},
        "Only admitted independent books can be evaluated",
    )
    return [code for code in (B1, B2) if code in eligible]


def _load(root, admitted):
    books = {}
    calendar = None
    for code in [REF, *admitted]:
        for scenario in SCENARIOS if code == REF else (*SCENARIOS, *CONTROLS):
            nav, exits = prior._read(
                root / code / scenario, calendar, cash=scenario == "ALLNAN"
            )
            if calendar is None:
                calendar = nav.index
            if code != REF and scenario == "S0":
                dev, _ = describe(nav, exits, *PERIODS["dev"])
                check(
                    dev["sharpe"] >= 0.8 and dev["total_return"] > 0, "Independent gate not met"
                )
            books[code, scenario] = nav, exits
    return books


def _mix(books, chosen):
    resets = []
    for code, (cash, weight) in PAIRS.items():
        for scenario in (*SCENARIOS, *CONTROLS):
            main = scenario if scenario in SCENARIOS else "S0"
            a, x = books[REF, main]
            b, y = books[chosen, scenario]
            nav, ledger = prior.capital_mix(a, b, weight)
            books[code, scenario] = nav, pd.concat([x, y]).sort_index(kind="stable")
            resets.extend({"code": code, "scenario": scenario, **r} for r in ledger)
            if scenario in SCENARIOS:
                # The cash benchmark independently incurs its own monthly turnover.
                level = pd.Series(INITIAL, index=a.index)
                empty, log = prior.capital_mix(a, level, weight)
                books[cash, scenario] = empty, x
                resets.extend({"code": cash, "scenario": scenario, **r} for r in log)
    return resets


def _controls(books, codes):
    result = {}
    for code in codes:
        base, original = books[code, "S0"]
        blank, zero_exits = books[code, "ALLNAN"]
        if code in PAIRS:
            benchmark = PAIRS[code][0]
            target, exits = books[benchmark, "S0"]
            pd.testing.assert_series_equal(blank, target, check_exact=True, check_names=False)
            pd.testing.assert_series_equal(
                zero_exits, exits.sort_index(kind="stable"), check_exact=True, check_names=False
            )
        else:
            benchmark = "CASH"
            check(blank.eq(INITIAL).all() and zero_exits.empty, "Empty inputs generated trades")
        future, alt = books[code, "FUTURE"]
        pd.testing.assert_series_equal(base.loc[:CUT], future.loc[:CUT], check_exact=True)
        pd.testing.assert_series_equal(
            original.loc[original.index <= CUT],
            alt.loc[alt.index <= CUT],
            check_exact=True,
        )
        shuffled = books[code, "SHUFFLE"][0]
        different = int(shuffled.ne(base).sum())
        future_diff = int(future.loc[future.index > CUT].ne(base.loc[base.index > CUT]).sum())
        check(different > 0 and future_diff > 0, "Ineffective shuffle or future perturbation")
        result[code] = {
            "allnan_matches": benchmark,
            "shuffle_changed_days": different,
            "future_cut": str(CUT.date()),
            "identical_nav_days": len(base.loc[:CUT]),
            "later_nav_changed_days": future_diff,
        }
    return result


def dsr(daily, dispersion):
    """Use the prior finite-sample estimates with the new registered family size."""
    moment = prior.dsr(daily, dispersion)
    sigma = max(dispersion, 1 / math.sqrt(len(daily) - 1))
    benchmark = float(
        sigma
        * (
            (1 - np.euler_gamma) * norm.isf(1 / TRIALS)
            + np.euler_gamma * norm.isf(math.exp(-1) / TRIALS)
        )
    )
    prob = float(norm.cdf((moment["daily_sr"] - benchmark) / moment["sr_standard_error"]))
    return {
        **{
            k: moment[k]
            for k in (
                "daily_sr",
                "skew",
                "pearson_kurtosis",
                "sr_standard_error",
                "development_daily_sr_std",
            )
        },
        "deflation_std_9": sigma,
        "benchmark_daily_sr_9": benchmark,
        "dsr_9": prob,
    }


def _dispersion(daily):
    distinct = {}
    for (code, scenario, period), values in daily.items():
        if (scenario, period) != ("S0", "dev"):
            continue
        if not any(np.array_equal(values, x) for x in distinct.values()):
            distinct[code] = values
    ratios = [x.mean() / x.std(ddof=1) for x in distinct.values()]
    return (float(np.std(ratios, ddof=1)) if len(ratios) > 1 else 0.0), list(distinct)


def _measure(books):
    rows, daily = {}, {}
    for (code, scenario), (nav, trades) in books.items():
        for period, bounds in PERIODS.items():
            key = (code, scenario, period)
            if code in (B1, B2) and scenario == "ALLNAN":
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
    dispersion, included = _dispersion(daily)
    for (code, scenario, period), row in rows.items():
        main = scenario if scenario in SCENARIOS else "S0"
        references = {"": REF}
        if code in PAIRS:
            references["cash_"] = PAIRS[code][0]
        for prefix, bench in references.items():
            base = rows[bench, main, period]
            row[prefix + "benchmark"] = bench
            for field in (
                "sharpe",
                "cagr",
                "max_drawdown",
                "outside_gain",
                "trade_win_rate",
                "completed_trades",
            ):
                row[prefix + "delta_" + field] = (
                    row[field] - base[field] if row[field] is not None else None
                )
            row[prefix + "nav_relative_gain"] = (1 + row["total_return"]) / (
                1 + base["total_return"]
            ) - 1
        if row["sharpe"] is not None:
            row.update(dsr(daily[code, scenario, period], dispersion))
        if scenario in CONTROLS:
            actual = rows[code, "S0", period]
            for field in ("cagr", "sharpe"):
                row["s0_minus_control_" + field] = (
                    actual[field] - row[field] if row[field] is not None else None
                )
    return rows, daily, dispersion, included


def _yearly(books, rows, daily):
    annual = prior._annual(books, rows, daily)
    mapping = {(r["code"], r["scenario"], r["year"]): r["return"] for r in annual}
    for r in annual:
        if r["code"] in PAIRS:
            cash = PAIRS[r["code"]][0]
            stress = r["scenario"] if r["scenario"] in SCENARIOS else "S0"
            r["cash_return_delta"] = r["return"] - mapping[cash, stress, r["year"]]
            r["cash_win"] = r["cash_return_delta"] > 0
    return annual


def _comparisons(codes, rows, daily):
    ci = []
    for scenario in SCENARIOS:
        for period in PERIODS:
            frame = pd.DataFrame({c: daily[c, scenario, period] for c in codes})
            for reference, options in [
                (REF, codes),
                *((c, [k]) for k, (c, _) in PAIRS.items()),
            ]:
                # The bootstrap utility uses the REF label as its contrast anchor.
                sample = (
                    frame[options]
                    if reference == REF
                    else frame[[reference, *options]].rename(columns={reference: REF})
                )
                for item in paired(sample, block=BLOCK, draws=DRAWS, seed=SEED):
                    code = item["code"]
                    if code == REF and reference != REF:
                        continue
                    field = "delta_sharpe" if reference == REF else "cash_delta_sharpe"
                    check(
                        abs(item["sharpe_delta"] - rows[code, scenario, period][field]) < 1e-11
                        and item["sharpe_delta_valid"] == DRAWS,
                        "Paired check",
                    )
                    ci.append(
                        {
                            "period": period,
                            "scenario": scenario,
                            "benchmark": reference,
                            "return_correlation": float(frame[code].corr(frame[reference])),
                            **item,
                        }
                    )
    return ci


def verdict(code, rows):
    full = rows[code, "S0", "full"]
    hold = rows[code, "S0", "holdout"]
    economic = {
        "sharpe": full["delta_sharpe"] >= 0.05,
        "cagr": full["delta_cagr"] >= 0.01,
        "drawdown": full["delta_max_drawdown"] >= -0.02,
        "nav": full["nav_relative_gain"] >= 0.01,
        "outside": full["delta_outside_gain"] > 0,
    }

    def positive(row, prefix=""):
        return row[prefix + "delta_sharpe"] > 0 and row[prefix + "delta_cagr"] > 0

    stress = {}
    cash = {"S0": positive(full, "cash_"), "holdout": positive(hold, "cash_")}
    for s in SCENARIOS[1:]:
        r = rows[code, s, "full"]
        stress[s] = positive(r) and r["delta_max_drawdown"] >= -0.02
        cash[s] = positive(r, "cash_")
    gates = {
        "economic": all(economic.values()),
        "holdout": positive(hold),
        "stress": all(stress.values()),
        "dsr": full["dsr_9"] >= 0.95,
        "cash": all(cash.values()),
    }
    return {
        "status": "PASS" if all(gates.values()) else "FAIL",
        "gates": gates,
        "economic": economic,
        "stress": stress,
        "cash": cash,
        "failed": [k for k, v in gates.items() if not v],
        "failed_economic": [k for k, v in economic.items() if not v],
        "failed_stress": [k for k, v in stress.items() if not v],
        "failed_cash": [k for k, v in cash.items() if not v],
    }


def _save(out, result, tables):
    result["tables_sha256"] = {}
    json.dumps(result, allow_nan=False)
    for name, data in tables.items():
        path = out / f"acceptance_{name}.csv"
        pd.DataFrame(data).to_csv(path, index=False)
        result["tables_sha256"][path.name] = sha256(path.read_bytes()).hexdigest()
    (out / "acceptance_summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def run(out: Path, eligible: list[str]):
    """Run conditional comparisons only after the independent development gate."""
    admitted = _eligible(eligible)
    out = Path(out)
    chosen = admitted[0]
    books = _load(out / "private" / "accounts", admitted)
    resets = _mix(books, chosen)
    controls = _controls(books, [*admitted, *PAIRS])
    rows, daily, dispersion, included = _measure(books)
    yearly = _yearly(books, rows, daily)
    codes = [c for c, s in books if s == "S0"]
    ci = _comparisons(codes, rows, daily)
    ready = []
    designs = {}
    for code in codes:
        item = {p: rows[code, "S0", p] for p in PERIODS}
        item["dev_year_wins"] = sum(
            r["win"]
            for r in yearly
            if r["code"] == code and r["scenario"] == "S0" and r["year"] <= 2023
        )
        item["paired"] = [r for r in ci if r["code"] == code and r["scenario"] == "S0"]
        if code in PAIRS:
            item.update(verdict(code, rows))
            item["dev_cash_year_wins"] = sum(
                r["cash_win"]
                for r in yearly
                if r["code"] == code and r["scenario"] == "S0" and r["year"] <= 2023
            )
            if item["status"] == "PASS":
                ready.append(code)
        else:
            item["status"] = "REFERENCE" if code == REF else "DIAGNOSTIC"
        if code in controls:
            item["controls"] = {s: rows[code, s, "full"] for s in CONTROLS}
        log = [r for r in resets if r["code"] == code and r["scenario"] == "S0"]
        if log:
            item.update(
                rebalance_fee=sum(r["fee"] for r in log),
                transfer=sum(r["transfer"] for r in log),
                rebalance_count=len(log) - 1,
            )
        designs[code] = item
    report = {
        "baseline": REF,
        "eligible": admitted,
        "selected": chosen,
        "designs": designs,
        "decision": "V1_CANDIDATE_READY_FOR_REVIEW" if ready else "KEEP_BASELINE_V1",
        "ready_for_review": ready,
        "trials": TRIALS,
        "controls": controls,
        "development_daily_sr_std": dispersion,
        "dispersion_codes": included,
        "monthly_transfer_bps": 10,
        "notes": "Capital-weighted marks with separate one-way transfer costs. Exit counts combine stock exits. Hedge costs affect NAV only. DSR evaluates absolute daily Sharpe. Paired intervals measure benchmark differences.",
    }
    _save(
        out,
        report,
        {
            "metrics": list(rows.values()),
            "annual": yearly,
            "paired": ci,
            "monthly_resets": resets,
            "stress": [
                v for (c, s, p), v in rows.items() if s in SCENARIOS[1:] and p == "full"
            ],
        },
    )
    return report
