"""Development-only reporting from five fixed designs and thirty account receipts.

The independent policy eligibility decision is deliberately outside this module.
"""

from __future__ import annotations

import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import kurtosis, norm, skew

from core.round40.stats import paired

OUT = Path(__file__).resolve().parents[2] / "result" / "round41"
START, LAST_SIGNAL, END = map(pd.Timestamp, ("2018-01-02", "2023-12-28", "2023-12-29"))
REF = "R7_REF"
CODES = (REF, "P2_HALF", "P2_COND", "P2_SMOOTH", "MARGIN")
SCENARIOS = ("S0", "S1", "S2", "S3", "S4", "S5")
YEARS = tuple(range(START.year, END.year + 1))
KEY = ["signal_date", "instrument_id"]
ANNUAL = math.sqrt(252)
BLOCK, DRAWS, SEED = 20, 5000, 41017
# Independent native reference receipt written before the candidate accounts.
REFERENCE_HASHES = {
    "orders_sha256": "807605c4875f3b3277212d8376c2ed41546f0f3274a38ed2e9c455273609427a",
    "trades_sha256": "cd04397bc2f861ccecce5378f4d51e62e5a1440333135a1c42af7ab8387dc9ee",
    "nav_sha256": "74909400c53922d42a5515af333cafed6be0033c1a891c0c685b6e0f4cef3b02",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def verify_receipts(records, anchor):
    keys = {(c, s) for c in CODES for s in SCENARIOS}
    receipts = {(r["code"], r["scenario"]): r for r in records}
    require(set(receipts) == keys and len(records) == len(keys), "Incomplete account registry")
    require(
        receipts[REF, "S0"] == anchor
        and all(anchor[k] == h for k, h in REFERENCE_HASHES.items()),
        "Native reference changed",
    )
    require(
        anchor["trades"] == 1501 and anchor["terminal_positions"] == 3,
        "Reference ledger boundary changed",
    )
    for (code, scenario), row in receipts.items():
        require(
            row["accounting_verified"] is True
            and row["terminal_positions"] >= 0
            and row["sell_tax_bps"] == 5
            and row["extra_bps"] == {"S1": 10, "S2": 20}.get(scenario, 0),
            f"Account or fee mismatch {code}/{scenario}",
        )
        require(
            row["last_nav"] == str(END.date())
            and START <= pd.Timestamp(row["last_exit"]) <= END,
            f"Out-of-window receipt {code}/{scenario}",
        )
        if scenario in ("S1", "S2"):
            require(
                row["orders_sha256"] == receipts[code, "S0"]["orders_sha256"],
                f"Slippage changed orders {code}/{scenario}",
            )
    return receipts


def bounded(path, columns, clocks):
    """Only project the requested columns with date predicates at scan time."""
    filters = []
    for key in clocks:
        end = LAST_SIGNAL if key == "signal_date" else END
        filters.extend([(key, ">=", START), (key, "<=", end)])
    data = pq.read_table(path, columns=columns, filters=filters, partitioning=None).to_pandas()
    require(
        len(data) == pq.ParquetFile(path).metadata.num_rows and not data.empty,
        "Null or out-of-window timestamp",
    )
    for key in clocks:
        date = pd.DatetimeIndex(data[key])
        require(
            date.tz is None and not date.hasnans and date.equals(date.normalize()),
            "Invalid local clock",
        )
    return data


def read_account(directory, row, calendar):
    code, scenario = row["code"], row["scenario"]
    where = directory / code / scenario
    for kind in ("nav", "trades", "orders"):
        require(
            digest(where / f"{kind}.parquet") == row[f"{kind}_sha256"],
            f"Changed {kind} for {code}/{scenario}",
        )
    n = bounded(where / "nav.parquet", ["trade_date", "total_asset"], ["trade_date"])
    nav = pd.Series(n.total_asset.to_numpy(dtype=float), index=pd.DatetimeIndex(n.trade_date))
    require(
        nav.index.is_unique
        and nav.index.is_monotonic_increasing
        and nav.index[0] == START
        and nav.index[-1] == END
        and len(nav) == 1457,
        f"Wrong NAV calendar {code}/{scenario}",
    )
    require(
        calendar is None or nav.index.equals(calendar), f"Unpaired account {code}/{scenario}"
    )
    orders = bounded(where / "orders.parquet", KEY, ["signal_date"])
    trades = bounded(
        where / "trades.parquet",
        [*KEY, "entry_date", "actual_exit_date", "ret"],
        ["signal_date", "entry_date", "actual_exit_date"],
    )
    require(
        not orders.duplicated(KEY).any()
        and not trades.duplicated(KEY).any()
        and not orders.instrument_id.isna().any()
        and orders.groupby("signal_date").size().max() <= 2
        and pd.MultiIndex.from_frame(trades[KEY]).isin(pd.MultiIndex.from_frame(orders)).all(),
        f"Trade outside selected slots {code}/{scenario}",
    )
    require(
        orders.signal_date.isin(nav.index).all()
        and trades.entry_date.isin(nav.index).all()
        and trades.actual_exit_date.isin(nav.index).all()
        and trades.signal_date.lt(trades.entry_date).all()
        and trades.entry_date.le(trades.actual_exit_date).all(),
        f"Trade timing {code}/{scenario}",
    )
    require(
        len(trades) == row["trades"]
        and str(trades.actual_exit_date.max().date()) == row["last_exit"],
        f"Unreconciled exits {code}/{scenario}",
    )
    return nav, trades.ret, row["terminal_positions"]


def describe(nav, realized, terminal):
    """Marked equity includes open positions. Only realized exits enter the win rate."""
    require(
        nav.index.is_unique and nav.index.is_monotonic_increasing and len(nav) > 3,
        "Invalid account calendar",
    )
    require(
        nav.iloc[0] == 300_000 and np.isfinite(nav).all() and nav.gt(0).all(),
        "Invalid account equity",
    )
    require(
        len(realized) > 0 and np.isfinite(realized).all() and terminal >= 0,
        "Invalid realized-trade sample",
    )
    daily = nav.pct_change(fill_method=None).iloc[1:]
    sd = daily.std(ddof=1)
    require(np.isfinite(daily).all() and sd > 0, "Undefined Sharpe")
    multiple = nav.iloc[-1] / nav.iloc[0]
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    metrics = {
        "n_obs": len(daily),
        "nav_start": float(nav.iloc[0]),
        "nav_end": float(nav.iloc[-1]),
        "total_return": float(multiple - 1),
        "cagr": float(multiple ** (1 / years) - 1),
        "sharpe": float(ANNUAL * daily.mean() / sd),
        "max_drawdown": float((nav / nav.cummax() - 1).min()),
        "completed_trades": len(realized),
        "trade_win_rate": float((realized > 0).mean()),
        "terminal_positions": int(terminal),
    }
    end = nav.groupby(nav.index.year).last()
    annual = end / end.shift(1, fill_value=nav.iloc[0]) - 1
    recomputed = (1 + daily).groupby(daily.index.year).prod() - 1
    np.testing.assert_allclose(annual, recomputed, rtol=0, atol=1e-12)
    return metrics, annual, daily


def deflated(frame):
    """Sample dispersion across five daily Sharpe ratios. Sensitivity uses a null SE floor."""
    require(
        tuple(frame.columns) == CODES
        and len(frame) > 3
        and np.isfinite(frame.to_numpy()).all(),
        "Incomplete DSR family",
    )
    sd = frame.std(ddof=1)
    require(sd.gt(0).all(), "Undefined account Sharpe")
    ratios = frame.mean() / sd
    spread = float(ratios.std(ddof=1))
    require(np.isfinite(spread) and spread > 0, "No cross-design variation")
    n = len(frame)
    output = []
    for code, series in frame.items():
        sr = float(ratios[code])
        asymmetry = float(skew(series, bias=False))
        pearson = float(kurtosis(series, fisher=False, bias=False))
        variance = (1 - asymmetry * sr + (pearson - 1) * sr**2 / 4) / (n - 1)
        require(variance > 0 and np.isfinite(variance), "Undefined Sharpe variance")
        row = {
            "code": code,
            "n": n,
            "daily_sr": sr,
            "skew": asymmetry,
            "pearson_kurtosis": pearson,
            "sr_standard_error": math.sqrt(variance),
            "cross_design_std": spread,
            "cross_design_variance": spread**2,
        }
        for attempts, sigma in [(5, spread), (188, max(spread, 1 / math.sqrt(n - 1)))]:
            null = sigma * (
                (1 - np.euler_gamma) * norm.isf(1 / attempts)
                + np.euler_gamma * norm.isf(math.exp(-1) / attempts)
            )
            row[f"deflation_std_{attempts}"] = sigma
            row[f"benchmark_daily_sr_{attempts}"] = float(null)
            row[f"dsr_{attempts}"] = float(norm.cdf((sr - null) / math.sqrt(variance)))
        require(0 <= row["dsr_188"] <= row["dsr_5"] <= 1, "Invalid sensitivity")
        output.append(row)
    return pd.DataFrame(output)


def summarize(books):
    metrics, years = [], []
    main = {}
    for s in SCENARIOS:
        data = {c: describe(*books[c, s]) for c in CODES}
        base, base_years, dates = data[REF]
        require(tuple(base_years.index) == YEARS, "Missing development year")
        for c, (stats, annual, daily) in data.items():
            require(daily.index.equals(dates.index), "Unequal return dates")
            gain = annual - base_years
            wins = int(gain.gt(0).sum())
            deltas = {
                "delta_" + k: stats[k] - base[k]
                for k in (
                    "sharpe",
                    "cagr",
                    "max_drawdown",
                    "completed_trades",
                    "trade_win_rate",
                    "total_return",
                )
            }
            metrics.append(
                {
                    "code": c,
                    "scenario": s,
                    **stats,
                    **deltas,
                    "nav_relative_gain": stats["nav_end"] / base["nav_end"] - 1,
                    "winning_years": wins,
                }
            )
            if s == "S0":
                main[c] = daily
                for y in YEARS:
                    years.append(
                        {
                            "code": c,
                            "year": y,
                            "return": float(annual[y]),
                            "return_delta": float(gain[y]),
                            "win": bool(gain[y] > 0),
                            "winning_years": wins,
                        }
                    )
    frame = pd.DataFrame(main)
    require(frame.index.min() >= START and frame.index.max() <= END, "Statistics window")
    paired_table = pd.DataFrame(paired(frame, block=BLOCK, draws=DRAWS, seed=SEED))
    tables = {
        "metrics": pd.DataFrame(metrics),
        "yearly": pd.DataFrame(years),
        "paired": paired_table,
        "dsr": deflated(frame),
    }
    for name, expected in {"metrics": 30, "yearly": 30, "paired": 5, "dsr": 5}.items():
        t = tables[name]
        require(
            len(t) == expected
            and not t.isna().any().any()
            and np.isfinite(t.select_dtypes("number").to_numpy()).all(),
            f"Invalid {name} table",
        )
    obs = tables["metrics"].set_index(["code", "scenario"], verify_integrity=True)
    for row in paired_table.itertuples():
        require(
            abs(row.sharpe_delta - obs.at[(row.code, "S0"), "delta_sharpe"]) < 1e-11
            and row.sharpe_delta_valid == DRAWS,
            "Paired point or valid count",
        )
    for row in tables["dsr"].itertuples():
        require(
            abs(row.daily_sr * ANNUAL - obs.at[(row.code, "S0"), "sharpe"]) < 1e-11, "DSR units"
        )
    for c, group in tables["yearly"].groupby("code"):
        require(
            group.win.sum() == obs.at[(c, "S0"), "winning_years"]
            and abs((group["return"] + 1).prod() - 1 - obs.at[(c, "S0"), "total_return"])
            < 1e-11,
            "Annual reconciliation",
        )
    return tables


def main():
    reference = read_json(OUT / "reference_audit.json")
    require(
        reference["reference"] == "R7_FS01122_DUAL90_10_CLEAN"
        and reference["completed"] == 1501
        and reference["signals_through"] == str(LAST_SIGNAL.date())
        and reference["nav_through"] == str(END.date()),
        "Development reference",
    )
    receipts = verify_receipts(
        read_json(OUT / "native_receipts.json"), read_json(OUT / "anchor.json")
    )
    books = {}
    calendar = None
    for c in CODES:
        for s in SCENARIOS:
            data = read_account(OUT / "private" / "accounts", receipts[c, s], calendar)
            if calendar is None:
                calendar = data[0].index
            books[c, s] = data
    tables = summarize(books)
    base = tables["metrics"].query("scenario=='S0'").set_index("code")
    receipt = {
        "integrity_pass": True,
        "period": [str(START.date()), str(END.date())],
        "scope": "Development-only diagnostics. No eligibility decision.",
        "baseline": reference["reference"],
        "native_accounts": len(books),
        "winning_years": base.winning_years.to_dict(),
        "roles": {
            "reference": REF,
            "frozen_control": "P2_HALF",
            "candidates": ["P2_COND", "P2_SMOOTH"],
            "research_control": "MARGIN",
        },
        "valuation": "Mark open positions at the cutoff. Include them in equity, count only completed exits in trade statistics.",
        "comparison": "All changes use R7 under identical stress. Annual gains use the prior year-end marked equity, with strict positive differences counted as wins.",
        "bootstrap": {
            "method": "Paired circular blocks. Pointwise 95% interval, S0 only.",
            "draws": DRAWS,
            "block": BLOCK,
            "seed": SEED,
        },
        "dsr": "S0 daily Sharpe across 5 preregistered designs. Use sample dispersion, skew and Pearson kurtosis. Sensitivity 188 floors dispersion at one null standard error.",
        "AUTO_PROMOTE": False,
        "PRODUCTION_CONFIG_CHANGED": False,
        "stats_sha256": digest(Path(__file__)),
        "receipts_sha256": {
            name: digest(OUT / name)
            for name in ("native_receipts.json", "anchor.json", "reference_audit.json")
        },
        "tables_sha256": {},
    }
    for name, frame in tables.items():
        path = OUT / f"{name}.csv"
        frame.to_csv(path, index=False)
        receipt["tables_sha256"][path.name] = digest(path)
    (OUT / "stats.json").write_text(
        json.dumps(receipt, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    print(receipt["winning_years"])


if __name__ == "__main__":
    main()
