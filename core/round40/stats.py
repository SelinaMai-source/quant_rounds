"""Frozen R7 comparisons on native ledgers and two explicitly synthetic capital mixes.

Run from the worktree root with python -m core.round40.stats.
No fitting, price data, changes to orders, or serialisation of individual trades.
"""

from __future__ import annotations

import itertools
import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

OUT = Path(__file__).resolve().parents[2] / "result" / "round40"
REF = "R7_REF"
SLEEVE = "SLEEVE_B_ONLY"
NATIVE = (REF, "P1_W05", "P1_W10", "P2_HALF", "P2_SKIP", SLEEVE)
MIXES = {"P3_80_20": 0.80, "P3_70_30": 0.70}
CODES = (*NATIVE, *MIXES)
SCENARIOS = ("S0", "S1", "S2", "S3", "S4", "S5")
PERIODS = {
    "full": ("2018-01-02", "2026-07-24"),
    "dev": ("2018-01-02", "2023-12-29"),
    "holdout": ("2024-01-01", "2026-07-24"),
}
SEED, DRAWS, BLOCK = 40017, 5000, 20
INITIAL = 300_000.0
ANNUAL = math.sqrt(252)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def validate_dates(dates):
    return (
        isinstance(dates, pd.DatetimeIndex)
        and dates.tz is None
        and not dates.hasnans
        and dates.equals(dates.normalize())
        and dates.is_unique
        and dates.is_monotonic_increasing
    )


def validate_nav(nav):
    check(
        validate_dates(nav.index) and len(nav) > 1,
        "NAV requires distinct increasing market dates",
    )
    check(np.isfinite(nav).all() and nav.gt(0).all(), "Non-positive or nonfinite NAV")
    check(nav.iloc[0] == INITIAL, "Initial NAV changed")


def read_native(directory, code, scenario, calendar):
    folder = directory / code / scenario
    receipt = json.loads((folder / "receipt.json").read_text())
    who = f"{code}/{scenario}"
    check(
        receipt["code"] == code and receipt["scenario"] == scenario,
        f"Account identity mismatch {who}",
    )
    expected = {"S1": {"buy_extra_slippage_bps": 10}, "S2": {"buy_extra_slippage_bps": 20}}.get(
        scenario
    )
    check(
        receipt["group"] == "accounts"
        and receipt["fee_schedule"] == "ROUND7_FLAT_5BP"
        and receipt["validation_hooks"] == expected,
        f"Wrong account or fee stress {who}",
    )
    check(
        receipt["accounting_pass"] is True
        and receipt["terminal_positions"] == 0
        and receipt["asset_identity_max_abs"] <= 1e-6
        and receipt["nav_days"] == 2076,
        f"Incomplete account audit {who}",
    )
    if expected is None and code == REF:
        check(
            receipt["label_check"]["status"] == "exact",
            f"Failed reference reconciliation {who}",
        )
    for kind in ("nav", "trades", "orders"):
        check(
            digest(folder / f"{kind}.parquet") == receipt[f"{kind}_sha256"],
            f"{kind} hash mismatch {who}",
        )
    frame = pd.read_parquet(folder / "nav.parquet", columns=["trade_date", "total_asset"])
    nav = pd.Series(
        frame.total_asset.to_numpy(dtype=float), index=pd.DatetimeIndex(frame.trade_date)
    )
    validate_nav(nav)
    if calendar is not None:
        check(nav.index.equals(calendar), f"Mismatched trading dates {who}")
    trades = pd.read_parquet(
        folder / "trades.parquet", columns=["entry_date", "actual_exit_date", "ret"]
    )
    check(
        len(trades) == receipt["completed_trades"] and len(trades) > 0,
        f"Incomplete trade ledger {who}",
    )
    dates = pd.to_datetime(trades.actual_exit_date)
    entries = pd.to_datetime(trades.entry_date)
    check(
        dates.isin(nav.index).all()
        and entries.isin(nav.index).all()
        and entries.le(dates).all(),
        f"Unmatched fills {who}",
    )
    check(np.isfinite(trades.ret).all(), f"Invalid realized returns {who}")
    realized = pd.Series(trades.ret.to_numpy(dtype=float), index=pd.DatetimeIndex(dates))
    record = {
        k: receipt[k]
        for k in ("code", "scenario", "nav_sha256", "trades_sha256", "completed_trades")
    }
    record.update(
        orders_sha256=receipt["orders_sha256"],
        fee_schedule=receipt["fee_schedule"],
        buy_extra_slippage_bps=(expected or {}).get("buy_extra_slippage_bps", 0),
        label_status=(receipt["label_check"] or {}).get("status", "slippage stress"),
        active_days=receipt["active_days"],
        selected_slots=receipt["orders"],
        receipt_sha256=digest(folder / "receipt.json"),
        nav_rows=len(nav),
        last_entry=str(entries.max().date()),
        last_exit=str(dates.max().date()),
        last_nav_move=str(nav.index[nav.diff().abs().gt(0)][-1].date()),
    )
    return nav, realized, record


def capital_mix(a, b, weight_a):
    """Reset before first return of each new month. Hold units, not weights, until then."""
    validate_nav(a)
    validate_nav(b)
    check(
        0 < weight_a < 1 and a.index.equals(b.index), "Invalid sleeve weights or trading dates"
    )
    prices = np.column_stack([a, b])
    changes = np.flatnonzero(np.diff(a.index.to_period("M").asi8)) + 1
    edges = np.r_[0, changes, len(prices)]
    target = np.array([weight_a, 1 - weight_a])
    total = np.empty(len(prices))
    weights = target.copy()
    ledger = []
    for lo, hi in itertools.pairwise(edges):
        # The first observation is an initial mark. Each later month starts at
        # the previous trading close, including the overnight move on its day one.
        base = max(lo - 1, 0)
        capital = total[base] if lo else INITIAL
        sleeves = (prices[lo:hi] / prices[base]) * target * capital
        total[lo:hi] = sleeves.sum(axis=1)
        end = sleeves[-1] / total[hi - 1]
        ledger.append(
            {
                "reset_date": str(a.index[lo].date()),
                "prior_weight_a": float(weights[0]),
                "target_weight_a": weight_a,
                "target_weight_b": 1 - weight_a,
                "end_weight_a": float(end[0]),
                "rebalance_fraction": float(abs(weight_a - weights[0])),
                "trading_dates": int(hi - lo),
            }
        )
        weights = end
    # A shared return stream must be invariant under the split, including
    # round-off. Verify the generic calculation before preserving that identity.
    if np.array_equal(prices[:, 0], prices[:, 1]):
        np.testing.assert_allclose(total, prices[:, 0], rtol=1e-12, atol=0)
        total = prices[:, 0].copy()
    nav = pd.Series(total, index=a.index)
    validate_nav(nav)
    # Independent recursion in return space guards against a missing first-day
    # move, a daily reset or an inadvertent capital restart at the year boundary.
    daily = prices[1:] / prices[:-1] - 1
    resets = set(changes)
    wa = weight_a
    for i, (ar, br) in enumerate(daily, 1):
        if i in resets:
            wa = weight_a
        growth = 1 + wa * ar + (1 - wa) * br
        check(abs(total[i] / total[i - 1] - growth) < 1e-12, "Monthly rebalance mismatch")
        wa = wa * (1 + ar) / growth
    return nav, ledger


def describe(nav, realized, start, end):
    """Count realizations by exit date, including open trades carried into the window."""
    selected = nav.loc[start:end]
    check(len(selected) > 2, "Empty or short account window")
    check(np.isfinite(selected).all() and (selected > 0).all(), "Invalid NAV in window")
    pos = nav.index.get_loc(selected.index[0])
    base = max(pos - 1, 0)
    marks = nav.iloc[base : pos + len(selected)]
    r = marks.pct_change(fill_method=None).iloc[1:]
    trades = realized.loc[(realized.index >= start) & (realized.index <= end)]
    check(len(trades) > 0 and np.isfinite(trades).all(), "No valid realized trades in window")
    check(np.isfinite(r).all() and r.std(ddof=1) > 0, "Constant or nonfinite account returns")
    multiple = float(marks.iloc[-1] / marks.iloc[0])
    days = (marks.index[-1] - marks.index[0]).days
    outside = r[~r.index.year.isin([2024, 2025])]
    stats = {
        "first_market_date": str(selected.index[0].date()),
        "start_nav_date": str(marks.index[0].date()),
        "end_date": str(marks.index[-1].date()),
        "n_obs": len(r),
        "nav_start": float(marks.iloc[0]),
        "nav_end": float(marks.iloc[-1]),
        "total_return": multiple - 1,
        "cagr": multiple ** (365.25 / days) - 1,
        "sharpe": float(ANNUAL * r.mean() / r.std(ddof=1)),
        "max_drawdown": float((marks / marks.cummax() - 1).min()),
        "completed_trades": len(trades),
        "trade_win_rate": float((trades > 0).mean()),
        "outside_gain": float((1 + outside).prod() - 1),
    }
    return stats, r


def paired(frame, *, block=BLOCK, draws=DRAWS, seed=SEED):
    """All columns share every circular-block resample. No independent leg sampling."""
    n = len(frame)
    x = frame.to_numpy(dtype=float)
    check(
        REF in frame and frame.columns.is_unique and validate_dates(frame.index),
        "Bad paired index",
    )
    check(0 < block <= n // 3 and draws > 0 and np.isfinite(x).all(), "Invalid paired sample")
    check((x.std(axis=0, ddof=1) > 0).all(), "Undefined Sharpe in paired sample")
    ref = frame.columns.get_loc(REF)
    rng = np.random.default_rng(seed)
    result = np.empty((draws, len(frame.columns)))

    # Each complete block is represented by its sum and sum of squares.
    # This is algebraically equivalent to materialising each sampled daily vector.
    def rolling(length):
        data = np.concatenate((x, x[: length - 1]))
        cumul = np.vstack((np.zeros(x.shape[1]), np.cumsum(data, axis=0)))
        quad = np.vstack((np.zeros(x.shape[1]), np.cumsum(data * data, axis=0)))
        return cumul[length:] - cumul[:-length], quad[length:] - quad[:-length]

    size, remainder = divmod(n, block)
    sums, squares = rolling(block)
    if remainder:
        tail, tail2 = rolling(remainder)
    for k in range(0, draws, 256):
        batch = min(draws - k, 256)
        idx = rng.integers(0, n, (batch, size + int(remainder > 0)))
        s = sums[idx[:, :size]].sum(axis=1)
        q = squares[idx[:, :size]].sum(axis=1)
        if remainder:
            s += tail[idx[:, -1]]
            q += tail2[idx[:, -1]]
        var = (q - s * s / n) / (n - 1)
        check((var > 0).all(), "Degenerate paired resample")
        sr = ANNUAL * (s / n) / np.sqrt(var)
        result[k : k + batch] = sr - sr[:, [ref]]
    points = ANNUAL * x.mean(axis=0) / x.std(axis=0, ddof=1)
    points = points - points[ref]
    rows = []
    for i, code in enumerate(frame.columns):
        values = result[:, i]
        lo, hi = np.quantile(values, [0.025, 0.975])
        rows.append(
            {
                "code": code,
                "n": n,
                "block": block,
                "draws": draws,
                "seed": seed,
                "sharpe_delta": float(points[i]),
                "sharpe_delta_low": float(lo),
                "sharpe_delta_high": float(hi),
                "sharpe_delta_positive_share": float((values > 0).mean()),
                "sharpe_delta_valid": int(np.isfinite(values).sum()),
            }
        )
    return rows


def deflation(frame):
    """Daily Sharpe across all eight frozen accounts, including the reference."""
    check(
        set(frame.columns) == set(CODES) and frame.columns.is_unique and len(frame) > 3,
        "Incomplete DSR family",
    )
    check(
        np.isfinite(frame.to_numpy()).all() and (frame.std(ddof=1) > 0).all(),
        "Invalid DSR inputs",
    )
    ratios = frame.mean() / frame.std(ddof=1)
    spread = float(ratios.std(ddof=1))
    check(spread > 0 and np.isfinite(spread), "No cross-sectional dispersion for DSR")
    n = len(frame)
    rows = []
    for code, r in frame.items():
        sr = float(ratios[code])
        asymmetry = float(skew(r, bias=False))
        pearson = float(kurtosis(r, fisher=False, bias=False))
        variance = (1 - asymmetry * sr + (pearson - 1) * sr**2 / 4) / (n - 1)
        check(variance > 0 and np.isfinite(variance), "Undefined Sharpe variance")
        row = {
            "code": code,
            "n": n,
            "daily_sr": sr,
            "cross_design_std": spread,
            "cross_design_variance": spread**2,
            "skew": asymmetry,
            "pearson_kurtosis": pearson,
            "sr_standard_error": math.sqrt(variance),
        }
        for trials, sigma in [(8, spread), (188, max(spread, 1 / math.sqrt(n - 1)))]:
            threshold = sigma * (
                (1 - np.euler_gamma) * norm.isf(1 / trials)
                + np.euler_gamma * norm.isf(math.exp(-1) / trials)
            )
            row[f"deflation_std_{trials}"] = sigma
            row[f"benchmark_daily_sr_{trials}"] = float(threshold)
            row[f"dsr_{trials}"] = float(norm.cdf((sr - threshold) / math.sqrt(variance)))
        check(0 <= row["dsr_188"] <= row["dsr_8"] <= 1, "Invalid DSR probability")
        rows.append(row)
    return rows


def passes(metrics, dsr):
    """Use equal-scenario controls throughout. A positive drawdown delta is better."""
    obs = metrics.set_index(["code", "scenario", "period"], verify_integrity=True)
    probability = dsr.set_index(["code", "period"], verify_integrity=True)
    rows = []
    for code in CODES:
        full = obs.loc[code, "S0", "full"]
        hold = obs.loc[code, "S0", "holdout"]
        prob = probability.at[(code, "full"), "dsr_8"]
        check(np.isfinite(prob) and 0 <= prob <= 1, "Missing DSR")
        economics = {
            "sharpe": full.delta_sharpe >= 0.05,
            "cagr": full.delta_cagr >= 0.01,
            "drawdown": full.delta_max_drawdown >= -0.02,
            "nav": full.nav_relative_gain >= 0.01,
            "outside": full.delta_outside_gain > 0,
        }
        stress = {}
        for scenario in SCENARIOS[1:]:
            x = obs.loc[code, scenario, "full"]
            stress[scenario] = (
                x.delta_sharpe > 0 and x.delta_cagr > 0 and x.delta_max_drawdown >= -0.02
            )
        tests = {
            "economic": all(economics.values()),
            "holdout": hold.delta_sharpe > 0 and hold.delta_cagr > 0,
            "stress": all(stress.values()),
            "dsr": prob >= 0.95,
        }
        failures = [name for name, value in tests.items() if not value]
        row = {
            "code": code,
            "status": "REFERENCE" if code == REF else ("FAIL" if failures else "PASS"),
            "eligible_for_review": code not in {REF, SLEEVE},
            **{f"{name}_pass": bool(value) for name, value in (tests | stress).items()},
            **{f"economic_{name}": bool(value) for name, value in economics.items()},
            "failed": "|".join(failures) if code != REF else "",
            "failed_economic": "|".join(k for k, v in economics.items() if not v)
            if code != REF
            else "",
            "failed_stress": "|".join(k for k, v in stress.items() if not v)
            if code != REF
            else "",
        }
        rows.append(row)
    return pd.DataFrame(rows)


def comparison(books):
    """Aggregate only ledgers sharing the same market calendar, with no forward filling."""
    metrics, annual, correlations, boot, ranks, resets = [], [], [], [], [], []
    for scenario in SCENARIOS:
        pairs = {code: books[code, scenario] for code in NATIVE}
        for code, weight in MIXES.items():
            mix, ledger = capital_mix(pairs[REF][0], pairs[SLEEVE][0], weight)
            resets.extend({"code": code, "scenario": scenario, **row} for row in ledger)
            pairs[code] = (mix, pd.concat([pairs[REF][1], pairs[SLEEVE][1]]))
        for period, (start, end) in PERIODS.items():
            observations = {}
            daily = {}
            for code, (nav, trades) in pairs.items():
                result, r = describe(nav, trades, start, end)
                observations[code] = result
                daily[code] = r
                if period == "full":
                    for year, sample in r.groupby(r.index.year):
                        annual.append(
                            {
                                "code": code,
                                "scenario": scenario,
                                "year": int(year),
                                "return": float((1 + sample).prod() - 1),
                                "n_obs": len(sample),
                            }
                        )
            base = observations[REF]
            for code, x in observations.items():
                delta = {
                    "delta_" + k: x[k] - base[k]
                    for k in ("cagr", "sharpe", "max_drawdown", "outside_gain")
                }
                metrics.append(
                    {
                        "code": code,
                        "scenario": scenario,
                        "period": period,
                        "account_type": "capital_mix" if code in MIXES else "native",
                        **x,
                        **delta,
                        "nav_relative_gain": x["nav_end"] / base["nav_end"] - 1
                        if period == "full"
                        else (1 + x["total_return"]) / (1 + base["total_return"]) - 1,
                    }
                )
            frame = pd.DataFrame(daily)
            check(np.isfinite(frame.to_numpy()).all(), "Missing trading day in return panel")
            correlations.append(
                {
                    "scenario": scenario,
                    "period": period,
                    "n_obs": len(frame),
                    "pearson": frame[REF].corr(frame[SLEEVE]),
                    "spearman": frame[REF].corr(frame[SLEEVE], method="spearman"),
                }
            )
            if scenario == "S0":
                boot.extend({"period": period, **row} for row in paired(frame))
                ranks.extend({"period": period, **row} for row in deflation(frame))
    years = pd.DataFrame(annual)
    base_years = years[years.code.eq(REF)].set_index(["scenario", "year"])["return"]
    years["return_delta"] = years["return"] - years.set_index(["scenario", "year"]).index.map(
        base_years
    )
    frames = {
        "metrics": pd.DataFrame(metrics),
        "sleeve_correlation": pd.DataFrame(correlations),
        "paired_bootstrap": pd.DataFrame(boot),
        "deflated_sharpe": pd.DataFrame(ranks),
        "yearly_performance": years,
        "p3_rebalance": pd.DataFrame(resets),
    }
    frames["economic_gates"] = passes(frames["metrics"], frames["deflated_sharpe"])
    return frames


def validate(frames):
    expected = {
        "metrics": 144,
        "sleeve_correlation": 18,
        "paired_bootstrap": 24,
        "deflated_sharpe": 24,
        "economic_gates": 8,
        "yearly_performance": 432,
        "account_evidence": 36,
        "p3_rebalance": 12 * 103,
    }
    for key, n in expected.items():
        table = frames[key]
        check(len(table) == n and not table.isna().any().any(), f"Incomplete {key}")
        check(np.isfinite(table.select_dtypes("number").to_numpy()).all(), f"Non-finite {key}")
    metrics = frames["metrics"].set_index(["code", "scenario", "period"], verify_integrity=True)
    anchor = metrics.loc[REF, "S0", "full"]
    for name, value in {
        "cagr": 0.46980280179436673,
        "sharpe": 1.6684780129023091,
        "max_drawdown": -0.25415996098636673,
        "nav_end": 8093822.742344557,
        "completed_trades": 2158,
        "n_obs": 2075,
        "trade_win_rate": 0.4453197405004634,
    }.items():
        check(
            math.isclose(anchor[name], value, rel_tol=0, abs_tol=1e-9), f"R7 mismatch in {name}"
        )
    for (code, scenario), years in frames["yearly_performance"].groupby(["code", "scenario"]):
        full = metrics.loc[code, scenario, "full"]
        dev = metrics.loc[code, scenario, "dev"]
        hold = metrics.loc[code, scenario, "holdout"]
        check(
            dev.nav_end == hold.nav_start and dev.n_obs + hold.n_obs == full.n_obs,
            "Period discontinuity",
        )
        check(
            dev.completed_trades + hold.completed_trades == full.completed_trades,
            "Exit count mismatch",
        )
        for part, lo, hi in [
            ("full", 2018, 2026),
            ("dev", 2018, 2023),
            ("holdout", 2024, 2026),
        ]:
            row = metrics.loc[code, scenario, part]
            data = years[years.year.between(lo, hi)]
            check(
                len(data) == hi - lo + 1 and data.n_obs.sum() == row.n_obs, "Incomplete years"
            )
            check(
                abs((1 + data["return"]).prod() - 1 - row.total_return) < 1e-10,
                "Annual compounding mismatch",
            )
            if code in MIXES:
                legs = [metrics.loc[k, scenario, part] for k in (REF, SLEEVE)]
                check(
                    sum(x.completed_trades for x in legs) == row.completed_trades,
                    "Synthetic trade count",
                )
                wins = sum(x.trade_win_rate * x.completed_trades for x in legs)
                check(
                    abs(wins / row.completed_trades - row.trade_win_rate) < 1e-12,
                    "Synthetic win rate",
                )
    for row in frames["paired_bootstrap"].itertuples():
        truth = metrics.at[(row.code, "S0", row.period), "delta_sharpe"]
        check(
            abs(truth - row.sharpe_delta) < 1e-10 and row.sharpe_delta_valid == DRAWS,
            "Unpaired Sharpe",
        )
    for row in frames["deflated_sharpe"].itertuples():
        truth = metrics.at[(row.code, "S0", row.period), "sharpe"]
        check(abs(truth - row.daily_sr * ANNUAL) < 1e-10, "DSR units mismatch")


def check_registration():
    path = OUT / "frozen_manifest.json"
    table = OUT / "multiple_testing_registry.csv"
    manifest = json.loads(path.read_text())
    check(manifest["baseline"] == "R7_FS01122_DUAL90_10_CLEAN", "Wrong baseline")
    check(
        manifest["fees"] == "ROUND7_FLAT_5BP" and manifest["retrain"] is False,
        "Wrong execution protocol",
    )
    check(manifest["registry_sha256"] == digest(table), "Registry hash mismatch")
    check(
        manifest["AUTO_PROMOTE"] is False and manifest["PRODUCTION_CONFIG_CHANGED"] is False,
        "Research only",
    )
    check(
        manifest["periods"] == {k: list(v) for k, v in PERIODS.items()},
        "Frozen windows changed",
    )
    check(manifest["scenarios"] == list(SCENARIOS), "Unexpected scenarios")
    check(
        set(manifest["codes"]) == set(CODES) and len(manifest["codes"]) == len(CODES),
        "Unexpected codes",
    )
    registry = pd.read_csv(table).set_index("code", verify_integrity=True)
    expected = {c: "candidate" for c in CODES}
    expected.update({REF: "reference", SLEEVE: "diagnostic"})
    check(
        registry.role.to_dict() == expected and registry.design.notna().all(),
        "Unexpected design roles",
    )
    check(
        registry.dsr_trials.eq(len(CODES)).all(),
        "Wrong DSR family",
    )
    return {"frozen_manifest_sha256": digest(path), "registry_sha256": digest(table)}


def main():
    identity = check_registration()
    index = json.loads((OUT / "native_receipts.json").read_text())
    records_by_key = [r for r in index if r["group"] == "accounts"]
    recorded = {(r["code"], r["scenario"]): r for r in records_by_key}
    check(len(recorded) == len(records_by_key) == 36, "Missing or duplicate account receipts")
    frozen = json.loads((OUT / "anchor.json").read_text())
    check(
        frozen.pop("exact_nav") is True
        and frozen.pop("exact_trades") is True
        and frozen == recorded[REF, "S0"],
        "Unverified reference",
    )
    identity["anchor_sha256"] = digest(OUT / "anchor.json")
    identity["native_receipts_sha256"] = digest(OUT / "native_receipts.json")
    books, records = {}, []
    calendar = None
    for code in NATIVE:
        for scenario in SCENARIOS:
            nav, trades, evidence = read_native(
                OUT / "private" / "accounts", code, scenario, calendar
            )
            receipt_path = OUT / "private" / "accounts" / code / scenario / "receipt.json"
            check(
                recorded[code, scenario] == json.loads(receipt_path.read_text()),
                "Inconsistent account receipt",
            )
            if scenario in {"S1", "S2"}:
                check(
                    evidence["orders_sha256"] == recorded[code, "S0"]["orders_sha256"],
                    "Added slippage changed orders",
                )
            if calendar is None:
                calendar = nav.index
                check(
                    len(calendar) == 2076
                    and calendar[0] == pd.Timestamp(PERIODS["full"][0])
                    and calendar[-1] == pd.Timestamp(PERIODS["full"][1]),
                    "Unexpected R7 horizon",
                )
            books[code, scenario] = (nav, trades)
            records.append(evidence)
    frames = comparison(books)
    frames["account_evidence"] = pd.DataFrame(records)
    validate(frames)
    gates = frames["economic_gates"]
    ready = list(gates.loc[gates.eligible_for_review & gates.status.eq("PASS"), "code"])
    receipt = {
        **identity,
        "decision": "V1_CANDIDATE_READY_FOR_REVIEW" if ready else "KEEP_BASELINE_V1",
        "ready_for_review": ready,
        "candidates": gates.set_index("code").to_dict(orient="index"),
        "AUTO_PROMOTE": False,
        "PRODUCTION_CONFIG_CHANGED": False,
        "fresh_validation": False,
        "baseline": "R7_FS01122_DUAL90_10_CLEAN",
        "integrity_pass": True,
        "native_accounts": len(records),
        "capital_mixes": len(MIXES) * len(SCENARIOS),
        "periods": PERIODS,
        "returns": "No capital restart. Window returns include the move from the preceding close. NAV relative gain uses each account normalized at the start of the window. Trade statistics use actual exit dates.",
        "correlation": "Pearson and Spearman on aligned daily net returns for reference and standalone sleeve B.",
        "gate_scope": "S0 full economic hurdle, holdout and S1-S5 improvements, full S0 DSR8. Sleeve B alone is diagnostic only.",
        "stats_sha256": digest(Path(__file__)),
        "capital_mix": "Same-scenario sleeve net returns. Restore target weights before each month's first return at prior closing equity. Drift intramonth. No extra rebalancing costs or share rounding. This is not a share-level executable account.",
        "completed_trades": "By actual exit date. The two sleeves' closed trades count separately even if repeated. Win rate is per trade, without capital weighting.",
        "dsr": "S0 daily Sharpe dispersion across all eight designs (sample variance). Main 8 trials. Sensitivity 188 uses the larger of observed cross-design dispersion and 1/sqrt(n-1). Neither statistic measures excess vs R7.",
        "bootstrap": {
            "method": "paired circular blocks, pointwise 95% interval",
            "seed": SEED,
            "block": BLOCK,
            "draws": DRAWS,
        },
    }
    paths = {}
    for name, frame in frames.items():
        path = OUT / f"{name}.csv"
        frame.to_csv(path, index=False)
        paths[path.name] = digest(path)
    receipt["tables_sha256"] = paths
    (OUT / "stats.json").write_text(
        json.dumps(receipt, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    print(receipt["decision"], ready)


if __name__ == "__main__":
    main()
