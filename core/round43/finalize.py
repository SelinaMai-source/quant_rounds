"""Reconcile capital, turnover and all registered outcomes without refitting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.round40.contract import PERIODS, digest, read, require, save

from .registry import A1, A2, B1, B2, CODES, OUT, PRIVATE, REF, ROOT
from .release import ledger_check, locked
from .sleeves import closing_prices


def _book(c, mode="S0"):
    return pd.read_parquet(
        PRIVATE / "full/private/accounts" / c / mode / "nav.parquet"
    ).set_index("trade_date", verify_integrity=True)


def period_costs():
    ref = _book(REF).total_asset.pct_change(fill_method=None)
    idx = closing_prices(full=True).pct_change(fill_method=None)
    rows = []
    for c in (B1, B2):
        z = _book(c)
        require(z.index.equals(ref.index) and ref.index.equals(idx.index), "Clock")
        prev = z.total_asset.shift()
        z["prior"] = prev
        z["stock_turn"] = (z.buy_notional + z.sell_notional) / (2 * prev)
        z["hedge_turn"] = z.hedge_turnover / prev if c == B2 else 0.0
        z["exposure"] = z.market_value / z.total_asset
        z["daily"] = z.total_asset.pct_change(fill_method=None)
        if c == B1:
            z["stock_fees"] = z.fees
            z["stock_gross_pnl"] = z.gross_pnl
            for k in ("hedge_pnl", "hedge_carry", "hedge_fees"):
                z[k] = 0.0
        np.testing.assert_allclose(
            z.total_asset.diff().iloc[1:], (z.gross_pnl - z.fees).iloc[1:], rtol=1e-9, atol=1e-6
        )
        np.testing.assert_allclose(
            z.fees, z.stock_fees + z.hedge_fees + z.hedge_carry, rtol=1e-9, atol=1e-6
        )
        for p, (a, b) in PERIODS.items():
            sub = z.loc[a:b].dropna(subset=["daily"])
            gross = sub.gross_pnl.sum()
            net = sub.total_asset.iloc[-1] - sub.prior.iloc[0]
            require(abs(gross - sub.fees.sum() - net) < 1e-5, "Period fees")
            x = idx.reindex(sub.index)
            rows.append(
                {
                    "code": c,
                    "period": p,
                    "n_obs": len(sub),
                    "stock_turnover_ann": sub.stock_turn.mean() * 252,
                    "hedge_turnover_ann": sub.hedge_turn.mean() * 252,
                    "average_close_exposure": sub.exposure.mean(),
                    "starting_nav": sub.prior.iloc[0],
                    "ending_nav": sub.total_asset.iloc[-1],
                    **{
                        k: float(sub[k].sum())
                        for k in (
                            "buy_notional",
                            "sell_notional",
                            "stock_gross_pnl",
                            "hedge_pnl",
                            "gross_pnl",
                            "stock_fees",
                            "hedge_carry",
                            "hedge_fees",
                            "fees",
                        )
                    },
                    "net_pnl": net,
                    "corr_r7": sub.daily.corr(ref),
                    "net_beta_to_index": sub.daily.cov(x) / x.var(ddof=1),
                    "index_return": float((1 + x).prod() - 1),
                }
            )
    return pd.DataFrame(rows)


def process():
    eligible = locked()
    summary = read(OUT / "acceptance_summary.json")
    require(
        summary["eligible"] == eligible == [B1, B2] and summary["selected"] == B1, "Release"
    )
    ledger_check(PRIVATE / "full", {c: read(OUT / f"full_{c}_receipt.json") for c in eligible})
    for k, h in summary["tables_sha256"].items():
        require(digest(OUT / k) == h, "Table changed")
    for s, row in read(OUT / "reference_receipts.json").items():
        for kind in ["nav", "trades"]:
            require(
                digest(PRIVATE / "full/private/accounts" / REF / s / (kind + ".parquet"))
                == row[kind + "_sha256"],
                "Reference drift",
            )
    costs = period_costs()
    costs.to_csv(OUT / "sleeve_costs.csv", index=False)
    outcomes = []
    for code in CODES:
        item = summary["designs"].get(code)
        if code in (A1, A2):
            row = summary["designs"][REF]["dev"] if code == A1 else {}
            record = {
                "code": code,
                "status": "STOPPED_AT_DEV",
                "dev_gate": "fallback" if code == A1 else "no eligible efficiency",
                "dev_sharpe": row.get("sharpe"),
                "dev_cagr": row.get("cagr"),
                "dev_maxdd": row.get("max_drawdown"),
                "dev_dsr": row.get("dsr_9"),
            }
        else:
            row = item["dev"]
            record = {
                "code": code,
                "status": item["status"],
                "dev_gate": "pass" if code in eligible else "fixed",
                "dev_sharpe": row["sharpe"],
                "dev_cagr": row["cagr"],
                "dev_maxdd": row["max_drawdown"],
                "dev_dsr": row["dsr_9"],
                "full_dsr": item["full"]["dsr_9"],
                "full_sharpe": item["full"]["sharpe"],
            }
        outcomes.append(record)
    pd.DataFrame(outcomes).to_csv(OUT / "trial_outcomes.csv", index=False, na_rep="NA")
    a = read(OUT / "timestamp_audit.json")
    require(
        a["total"]["pre_match"] == 0
        and a["total"]["official"] == a["total"]["late"] + a["total"]["same_second_unproven"],
        "Invalid timing split",
    )
    for key in ("dev", "holdout", "full"):
        for c in eligible:
            r = costs[(costs.period == key) & (costs.code == c)].iloc[0]
            value = summary["designs"][c][key]
            require(
                abs(r.net_pnl - (value["nav_end"] - value["nav_start"])) < 1e-6,
                "Closing difference",
            )
    report = {
        "decision": summary["decision"],
        "AUTO_PROMOTE": False,
        "PRODUCTION_CONFIG_CHANGED": False,
        "baseline": "R7_FS01122_DUAL90_10_CLEAN",
        "api_requests_llm": 0,
        "llm_cost_cny": 0,
        "time_eligibility": a["total"],
        "opening": read(OUT / "auction_gate.json"),
        "auction_native": read(OUT / "opening_native.json")["accounts"],
        "designs": outcomes,
        "trials": summary["trials"],
        "independent_release": eligible,
        "mix_source": summary["selected"],
        "controls": summary["controls"],
        "mixes": {
            c: {
                k: d[k]
                for k in (
                    "status",
                    "gates",
                    "failed_economic",
                    "failed_stress",
                    "failed_cash",
                    "full",
                    "holdout",
                )
            }
            for c, d in summary["designs"].items()
            if c.startswith("R43_C_")
        },
        "checksums": {
            p.name: digest(p)
            for p in sorted(OUT.iterdir())
            if p.suffix in (".json", ".csv") and p.name != "decision.json"
        },
        "implementation_at_audit": {
            p.name: digest(p) for p in sorted((ROOT / "core/round43").glob("*.py"))
        },
    }
    save(OUT / "decision.json", report)
    print(summary["decision"])


if __name__ == "__main__":
    process()
