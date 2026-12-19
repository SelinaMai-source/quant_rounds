"""One frozen survivor versus R7. No screen, tuning or other ledger is consulted."""

from __future__ import annotations

import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import kurtosis, norm, skew

from core.round40.stats import describe, paired, validate_nav

OUT = Path(__file__).resolve().parents[2] / "result" / "round41"
REF, TEST = "R7_REF", "P2_SMOOTH"
ALLOWED = (REF, TEST)
SCENARIOS = ("S0", "S1", "S2", "S3", "S4", "S5")
PERIODS = {
    "full": ("2018-01-02", "2026-07-24"),
    "dev": ("2018-01-02", "2023-12-29"),
    "holdout": ("2024-01-01", "2026-07-24"),
}
START, END = map(pd.Timestamp, PERIODS["full"])
KEY = ["signal_date", "instrument_id"]
BLOCK, DRAWS, SEED = 20, 5000, 41017


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def authorize(lock, gate_bytes):
    require(
        lock["allowed"] == list(ALLOWED), "Only the reference and one locked design may be read"
    )
    require(lock["development_gate_sha256"] == digest(gate_bytes), "Development gate changed")
    gate = json.loads(gate_bytes)
    require(gate["eligible"] == [TEST], "Unapproved release")
    require(
        lock.get("AUTO_PROMOTE", False) is False
        and lock.get("PRODUCTION_CONFIG_CHANGED", False) is False,
        "Research only",
    )
    sigma = lock["development_daily_sr_std"]
    require(
        type(sigma) in {int, float} and math.isfinite(sigma) and sigma > 0,
        "No locked dispersion",
    )
    return float(sigma)


def verify_records(rows):
    receipts = {(r["code"], r["scenario"]): r for r in rows}
    expected = {(c, s) for c in ALLOWED for s in SCENARIOS}
    require(
        len(rows) == len(expected) and set(receipts) == expected,
        "Unexpected or duplicate receipt",
    )
    for (code, scenario), r in receipts.items():
        require(
            r["accounting_verified"] is True
            and r["terminal_positions"] == 0
            and r["sell_tax_bps"] == 5
            and r["extra_bps"] == {"S1": 10, "S2": 20}.get(scenario, 0),
            f"Unreconciled ledger or execution costs for {code}/{scenario}",
        )
        require(
            r["last_nav"] == str(END.date()) and START <= pd.Timestamp(r["last_exit"]) <= END,
            "Inconsistent receipt horizon",
        )
        if scenario in ("S1", "S2"):
            require(
                r["orders_sha256"] == receipts[code, "S0"]["orders_sha256"],
                "Slippage changed orders",
            )
    return receipts


def scan(folder, row, kind, cols, clocks):
    path = folder / f"{kind}.parquet"
    require(
        path.is_file() and not path.is_symlink() and path.resolve() == path,
        "Unexpected ledger path",
    )
    require(digest(path.read_bytes()) == row[f"{kind}_sha256"], f"{kind} hash mismatch")
    filters = []
    for clock in clocks:
        filters.extend([(clock, ">=", START), (clock, "<=", END)])
    table = pq.read_table(path, columns=cols, filters=filters, partitioning=None)
    require(
        table.num_rows == pq.ParquetFile(path).metadata.num_rows and table.num_rows > 0,
        "Invalid ledger clock",
    )
    frame = table.to_pandas()
    for clock in clocks:
        d = pd.DatetimeIndex(frame[clock])
        require(
            d.tz is None and not d.hasnans and d.equals(d.normalize()), "Invalid date field"
        )
    return frame


def read_books(receipts):
    data = {}
    calendar = None
    for code in ALLOWED:
        for scenario in SCENARIOS:
            folder = OUT / "private" / "acceptance" / code / scenario
            row = receipts[code, scenario]
            levels = scan(folder, row, "nav", ["trade_date", "total_asset"], ["trade_date"])
            nav = levels.set_index("trade_date").total_asset.astype(float)
            validate_nav(nav)
            if calendar is None:
                calendar = nav.index
                require(
                    len(calendar) == 2076 and calendar[0] == START and calendar[-1] == END,
                    "Reference dates",
                )
            require(nav.index.equals(calendar), "Unpaired ledgers")
            fills = scan(
                folder,
                row,
                "trades",
                [*KEY, "entry_date", "actual_exit_date", "ret"],
                ["signal_date", "entry_date", "actual_exit_date"],
            )
            orders = scan(folder, row, "orders", KEY, ["signal_date"])
            require(
                not orders.isna().any().any()
                and not orders.duplicated(KEY).any()
                and orders.groupby("signal_date").size().max() <= 2
                and orders.signal_date.isin(calendar).all(),
                "Bad selection ledger",
            )
            require(
                len(fills) == row["trades"]
                and not fills.duplicated(KEY).any()
                and np.isfinite(fills.ret).all()
                and str(fills.actual_exit_date.max().date()) == row["last_exit"],
                "Bad realized trade ledger",
            )
            require(
                fills.entry_date.isin(calendar).all()
                and fills.actual_exit_date.isin(calendar).all()
                and fills.signal_date.lt(fills.entry_date).all()
                and fills.entry_date.le(fills.actual_exit_date).all()
                and pd.MultiIndex.from_frame(fills[KEY])
                .isin(pd.MultiIndex.from_frame(orders))
                .all(),
                "Misaligned trade",
            )
            data[code, scenario] = nav, fills.set_index("actual_exit_date").ret
    return data


def dsr(daily, dispersion):
    """Keep dispersion fixed at the five-design value from development, in daily units."""
    x = np.asarray(daily, dtype=float)
    n = len(x)
    require(
        n > 3
        and np.isfinite(x).all()
        and x.std(ddof=1) > 0
        and math.isfinite(dispersion)
        and dispersion > 0,
        "Bad DSR inputs",
    )
    sr = float(x.mean() / x.std(ddof=1))
    asymmetry = float(skew(x, bias=False))
    pearson = float(kurtosis(x, fisher=False, bias=False))
    variance = (1 - asymmetry * sr + (pearson - 1) * sr * sr / 4) / (n - 1)
    require(variance > 0 and math.isfinite(variance), "Invalid Sharpe variance")
    row = {
        "daily_sr": sr,
        "skew": asymmetry,
        "pearson_kurtosis": pearson,
        "sr_standard_error": math.sqrt(variance),
        "development_daily_sr_std": dispersion,
    }
    for trials, sigma in ((5, dispersion), (188, max(dispersion, 1 / math.sqrt(n - 1)))):
        threshold = sigma * (
            (1 - np.euler_gamma) * norm.isf(1 / trials)
            + np.euler_gamma * norm.isf(math.exp(-1) / trials)
        )
        row[f"deflation_std_{trials}"] = sigma
        row[f"benchmark_daily_sr_{trials}"] = float(threshold)
        row[f"dsr_{trials}"] = float(norm.cdf((sr - threshold) / math.sqrt(variance)))
    require(0 <= row["dsr_188"] <= row["dsr_5"] <= 1, "Invalid probabilities")
    return row


def compare(books, dispersion):
    metrics, yearly, bootstrap = [], [], []
    for scenario in SCENARIOS:
        for period, (start, end) in PERIODS.items():
            samples = {}
            base = None
            for code in ALLOWED:
                nav, trades = books[code, scenario]
                obs, samples[code] = describe(nav, trades, start, end)
                if code == REF:
                    base = obs
                delta = {
                    f"delta_{name}": obs[name] - base[name]
                    for name in (
                        "sharpe",
                        "cagr",
                        "max_drawdown",
                        "outside_gain",
                        "trade_win_rate",
                        "completed_trades",
                    )
                }
                metrics.append(
                    {
                        "code": code,
                        "scenario": scenario,
                        "period": period,
                        **obs,
                        **delta,
                        "nav_relative_gain": (1 + obs["total_return"])
                        / (1 + base["total_return"])
                        - 1,
                        **dsr(samples[code], dispersion),
                    }
                )
            require(
                samples[REF].index.equals(samples[TEST].index), "Mismatched comparison dates"
            )
            frame = pd.DataFrame(samples)
            if period == "full":
                yy = (1 + frame).groupby(frame.index.year).prod() - 1
                for code in ALLOWED:
                    for year, g in yy.iterrows():
                        yearly.append(
                            {
                                "code": code,
                                "scenario": scenario,
                                "year": int(year),
                                "return": float(g[code]),
                                "return_delta": float(g[code] - g[REF]),
                                "win": bool(g[code] > g[REF]),
                            }
                        )
            if scenario == "S0":
                bootstrap.extend(
                    {"period": period, **row}
                    for row in paired(frame, block=BLOCK, draws=DRAWS, seed=SEED)
                )
    return {
        "acceptance_metrics": pd.DataFrame(metrics),
        "acceptance_yearly": pd.DataFrame(yearly),
        "acceptance_paired": pd.DataFrame(bootstrap),
    }


def validate(tables):
    for name, n in (
        ("acceptance_metrics", 36),
        ("acceptance_yearly", 108),
        ("acceptance_paired", 6),
    ):
        data = tables[name]
        require(
            len(data) == n
            and not data.isna().any().any()
            and np.isfinite(data.select_dtypes("number").to_numpy()).all(),
            f"Invalid table {name}",
        )
    index = tables["acceptance_metrics"].set_index(
        ["code", "scenario", "period"], verify_integrity=True
    )
    for (c, s), annual in tables["acceptance_yearly"].groupby(["code", "scenario"]):
        full, dev, hold = [index.loc[c, s, p] for p in PERIODS]
        require(
            dev.nav_end == hold.nav_start
            and dev.n_obs + hold.n_obs == full.n_obs
            and dev.completed_trades + hold.completed_trades == full.completed_trades,
            "Period boundary changed",
        )
        for p, (start, end) in PERIODS.items():
            obs = index.loc[c, s, p]
            sel = annual[annual.year.between(int(start[:4]), int(end[:4]))]
            require(
                abs((sel["return"] + 1).prod() - 1 - obs.total_return) < 1e-10,
                "Annual return mismatch",
            )
            require(
                abs(obs.daily_sr * math.sqrt(252) - obs.sharpe) < 1e-11,
                "Unexpected Sharpe units",
            )
    for row in tables["acceptance_paired"].itertuples():
        require(
            abs(row.sharpe_delta - index.at[(row.code, "S0", row.period), "delta_sharpe"])
            < 1e-11
            and row.sharpe_delta_valid == DRAWS,
            "Invalid paired result",
        )
    reference = index.loc[REF, "S0", "full"]
    for k, x in {
        "completed_trades": 2158,
        "n_obs": 2075,
        "nav_end": 8093822.742344557,
        "sharpe": 1.6684780129023091,
        "cagr": 0.46980280179436673,
        "max_drawdown": -0.25415996098636673,
    }.items():
        require(math.isclose(reference[k], x, abs_tol=1e-9, rel_tol=0), f"R7 mismatch {k}")
    for c, sharpe, ret in [(REF, 1.287255, 0.297901), (TEST, 1.305308, 0.302124)]:
        row = index.loc[c, "S0", "dev"]
        require(
            row.n_obs == 1456
            and row.completed_trades == 1501
            and abs(row.sharpe - sharpe) < 1e-6
            and abs(row.cagr - ret) < 1e-6,
            "Development window not reproduced",
        )


def verdict(metrics):
    obs = metrics[metrics.code == TEST].set_index(["scenario", "period"], verify_integrity=True)
    full, hold = obs.loc["S0", "full"], obs.loc["S0", "holdout"]
    flags = {
        "sharpe": bool(full.delta_sharpe >= 0.05),
        "cagr": bool(full.delta_cagr >= 0.01),
        "drawdown": bool(full.delta_max_drawdown >= -0.02),
        "nav": bool(full.nav_relative_gain >= 0.01),
        "outside": bool(full.delta_outside_gain > 0),
    }
    stress = {}
    for scenario in SCENARIOS[1:]:
        x = obs.loc[scenario, "full"]
        stress[scenario] = bool(
            x.delta_sharpe > 0 and x.delta_cagr > 0 and x.delta_max_drawdown >= -0.02
        )
    gates = {
        "economic": all(flags.values()),
        "holdout": bool(hold.delta_sharpe > 0 and hold.delta_cagr > 0),
        "stress": all(stress.values()),
        "dsr": bool(full.dsr_5 >= 0.95),
    }
    ready = all(gates.values())
    return {
        "baseline": REF,
        "code": TEST,
        "status": "PASS" if ready else "FAIL",
        "decision": "V1_CANDIDATE_READY_FOR_REVIEW" if ready else "KEEP_BASELINE_V1",
        "ready_for_review": [TEST] if ready else [],
        "gates": gates,
        "economic": flags,
        "stress": stress,
        "failed": [k for k, v in gates.items() if not v],
        "failed_stress": [k for k, v in stress.items() if not v],
        "failed_economic": [k for k, v in flags.items() if not v],
        "dsr_5": float(full.dsr_5),
        "dsr_188": float(full.dsr_188),
        "AUTO_PROMOTE": False,
        "PRODUCTION_CONFIG_CHANGED": False,
    }


def main():
    lock_bytes = (OUT / "acceptance_lock.json").read_bytes()
    lock = json.loads(lock_bytes)
    dispersion = authorize(lock, (OUT / "development_gate.json").read_bytes())
    receipts = (OUT / "acceptance_receipts.json").read_bytes()
    approved = verify_records(json.loads(receipts))
    tables = compare(read_books(approved), dispersion)
    validate(tables)
    report = verdict(tables["acceptance_metrics"])
    report.update(
        integrity_pass=True,
        allowed=list(ALLOWED),
        development_daily_sr_std=dispersion,
        development_gate_sha256=lock["development_gate_sha256"],
        acceptance_lock_sha256=digest(lock_bytes),
        acceptance_receipts_sha256=digest(receipts),
        fresh_validation=False,
        periods=PERIODS,
        dsr_method="Full S0 DSR uses frozen five-design daily Sharpe dispersion. The 188-trial sensitivity adds a null standard error floor. Other periods and stresses are descriptive.",
        interval="Paired circular blocks of 20 trading days, 5000 draws, seed 41017. Pointwise 95% interval.",
        tables_sha256={},
    )
    for name, frame in tables.items():
        path = OUT / f"{name}.csv"
        frame.to_csv(path, index=False)
        report["tables_sha256"][path.name] = digest(path.read_bytes())
    (OUT / "acceptance_gates.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    print(report["decision"], report["failed"], report["failed_stress"])


if __name__ == "__main__":
    main()
