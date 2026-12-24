"""Summarize sealed accounts without calling the execution engine."""

from freeze import CODES, HERE, OLD, require, sha, verify
import json
import numpy as np
import pandas as pd
from core.round44 import stats

BOOKS = HERE / "private"
FEES = ["S0", "S1", "S2", "S3"]
PERIODS = [(2024, 2026), (2024, 2025), (2024, 2024), (2025, 2025), (2026, 2026)]
DATES = ("2024-01-02", "2026-07-24")


def dump(path, data):
    (HERE / path).write_text(
        json.dumps(
            data, ensure_ascii=False, indent=2, allow_nan=False, default=lambda x: x.item()
        )
        + "\n"
    )


def cash(t):
    y = t.copy()
    y["rank"] = (
        (y.target_name_budget / y.entry_portfolio_nav / y.allocation_multiplier)
        .round(2)
        .map({0.3: 1, 0.1: 2})
    )
    require(y["rank"].notna().all(), "rank")
    y["profit"] = (y.sell_proceeds + y.cash_dividend - y.buy_cost) / y.buy_cost
    return y.set_index(["signal_date", "rank"], verify_integrity=True)[
        ["instrument_id", "profit", "entry_date"]
    ]


def attribute(tables):
    merged = tables[0].join(tables[1], how="outer", lsuffix="_R7", rsuffix="_F11")
    merged["group"] = np.select(
        [
            merged.profit_R7.isna(),
            merged.profit_F11.isna(),
            merged.instrument_id_R7.eq(merged.instrument_id_F11),
        ],
        ["F11_only", "R7_only", "same"],
        default="substitution",
    )
    merged.reset_index().to_csv(BOOKS / "matched_trades.csv", index=False)
    out = (
        merged.reset_index()
        .groupby(["group", "rank"])
        .agg(events=("rank", "size"), R7=("profit_R7", "mean"), F11=("profit_F11", "mean"))
    )
    out.to_csv(HERE / "switches.csv")
    print(out.to_string())


def paired(b):
    x = np.column_stack([b[code].daily_return.to_numpy() for code in CODES])
    growth, sr = stats._draws(x, block=20, draws=5000, seed=44017)
    delta = np.diff(x.mean(axis=0) / x.std(axis=0, ddof=1) * np.sqrt(252)).item()
    diff = np.diff(np.log1p(x), axis=1).reshape(-1)
    piece = pd.DataFrame(dict(date=b[CODES[0]].trade_date, dlog=diff))
    yearly = piece.groupby(piece.date.dt.year).dlog.sum()
    best = int(yearly.idxmax())
    top = piece.nlargest(2, "dlog")
    drop = piece.date.dt.year == best
    dates = piece.date.isin(top.date)
    ans = dict(
        n=len(piece),
        sharpe_delta=delta,
        ci=list(stats._interval(sr[:, 1])),
        right_tail_p=stats._sharpe_test(sr[:, 1], delta),
        relative_growth=np.expm1(diff.sum()),
        best_year=best,
        without_year=np.expm1(diff[~drop].sum()),
        top_days=top.date.dt.strftime("%Y-%m-%d").tolist(),
        without_days=np.expm1(diff[~dates].sum()),
        without_both=np.expm1(diff[~(dates | drop)].sum()),
        positive_months=int((piece.groupby(piece.date.dt.to_period("M")).dlog.sum() > 0).sum()),
        months=int(piece.date.dt.to_period("M").nunique()),
    )
    dump("paired.json", ans)
    print(ans)
    nav = pd.DataFrame(
        dict(date=piece.date, R7=b[CODES[0]].total_asset, F11=b[CODES[1]].total_asset)
    )
    nav["relative"] = nav.F11 / nav.R7 - 1
    nav.to_csv(BOOKS / "curve.csv", index=False)


def original_resets(b):
    prior = []
    for code in CODES:
        for y in (2024, 2025, 2026):
            stage = "stage2" if y == 2026 else f"reset_{y}"
            f = OLD / f"private/accounts/daily/{stage}/S0/{code}.parquet"
            tag = "main" if code == "R7_REF" else "direct2"
            idx = pd.read_csv(
                OLD / f"receipts_{tag}.csv", usecols=["code", "stage", "fee", "daily_sha256"]
            )
            require(
                sha(f)
                == idx.loc[
                    (idx.stage == stage) & (idx.fee == "S0") & (idx.code == code),
                    "daily_sha256",
                ].item(),
                "old hash",
            )
            d = pd.read_parquet(
                f,
                filters=[
                    ("trade_date", ">=", pd.Timestamp(y, 1, 1)),
                    ("trade_date", "<=", min(pd.Timestamp(y, 12, 31), pd.Timestamp(DATES[-1]))),
                ],
            )
            require(d.total_asset.iloc[0] == 300000, "initial")
            if y == 2024:
                current = b[code].loc[b[code].trade_date.dt.year == y]
                pd.testing.assert_frame_equal(
                    current[d.columns].reset_index(drop=True),
                    d.reset_index(drop=True),
                    check_dtype=False,
                    check_exact=True,
                )
            m, _ = stats._slice(d, y, y)
            prior.append(dict(code=code, year=y, **m))
    pd.DataFrame(prior).to_csv(HERE / "archived_cash_resets.csv", index=False)
    print("ARCHIVED RESETS", [(z["year"], z["code"], round(z["net_return"], 6)) for z in prior])


def main():
    verify()
    receipts = json.loads((HERE / "receipts.json").read_text())
    require(
        [(r["fee"], r["code"]) for r in receipts] == [(f, k) for f in FEES for k in CODES],
        "unexpected accounts",
    )
    rows = []
    primary = {}
    matches = []
    for r in receipts:
        fee, code = r["fee"], r["code"]
        root = BOOKS / f"{fee}_{code}"
        require(
            sha(HERE / "locked.json") == r["protocol_sha"]
            and sha(root / "daily.parquet") == r["daily"]
            and sha(root / "closed.parquet") == r["closed"],
            "receipt",
        )
        d = pd.read_parquet(root / "daily.parquet")
        t = pd.read_parquet(root / "closed.parquet")
        require(
            d.trade_date.is_monotonic_increasing
            and d.trade_date.is_unique
            and tuple(d.trade_date.iloc[[0, -1]].dt.strftime("%Y-%m-%d")) == DATES
            and d.total_asset.iloc[0] == 300000
            and len(t) == d.trades.sum(),
            "bounds or trades",
        )
        require(
            t.signal_date.min() >= d.trade_date.min()
            and t.actual_exit_date.max() <= d.trade_date.max(),
            "trade dates",
        )
        t_pnl = t.sell_proceeds + t.cash_dividend - t.buy_cost
        require(t_pnl.gt(0).sum() == d.wins.sum(), "wins")
        if not primary:
            calendar = d.trade_date
        pd.testing.assert_series_equal(d.trade_date, calendar)
        for a, z in PERIODS:
            m, _ = stats._slice(d, a, z)
            rows.append(dict(fee=fee, code=code, period=f"{a}-{z}", **m))
        if fee == "S0":
            primary[code] = d
            matches.append(cash(t))
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "metrics.csv", index=False)
    print(
        table.loc[
            table.period.eq("2024-2026") | table.fee.eq("S0"),
            [
                "fee",
                "code",
                "period",
                "nav",
                "net_return",
                "cagr",
                "sharpe",
                "max_dd",
                "trades",
                "win_rate",
            ],
        ].to_string(index=False)
    )
    paired(primary)
    attribute(matches)
    original_resets(primary)


if __name__ == "__main__":
    main()
