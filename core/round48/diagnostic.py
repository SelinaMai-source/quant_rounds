"""Attribution on the three prespecified development accounts, with no new backtests."""

import numpy as np
import pandas as pd
from core.round44 import stats
from .contract import END, OUT, P, REF, check, load


def trades(code):
    t = pd.read_parquet(P / "books" / f"{code}_0" / "2018-2023-trades.parquet")
    check(t.actual_exit_date.le(END).all(), "development trades only")
    budget = t.target_name_budget / (t.entry_portfolio_nav * t.allocation_multiplier)
    check((np.isclose(budget, 0.30) | np.isclose(budget, 0.10)).all(), "slot weights")
    t["slot"] = np.where(np.isclose(budget, 0.30), 1, 2)
    t["net"] = (t.sell_proceeds + t.cash_dividend) / t.buy_cost - 1
    return t.set_index(["signal_date", "slot"], verify_integrity=True)[
        ["instrument_id", "net", "allocation_multiplier"]
    ]


def main():
    plans = load(OUT / "frozen_manifest.json")["registry"]
    codes = [REF] + [r["code"] for r in plans if r["inputs"]]
    baseline = trades(REF)
    returns = {}
    changes = []
    for code in codes:
        daily = pd.read_parquet(P / "books" / f"{code}_0" / "2018-2023.parquet")
        check(daily.trade_date.max() == END and len(daily) == 1457, "account dates")
        returns[code] = daily.set_index("trade_date").daily_return
        if code == REF:
            continue
        t = trades(code)
        x = baseline.join(t, how="outer", lsuffix="_ref")
        for slot in (1, 2):
            b = x.xs(slot, level="slot")
            pairs = b.dropna()
            diff = pairs[pairs.instrument_id_ref != pairs.instrument_id]
            delta = diff.net - diff.net_ref
            changes.append(
                dict(
                    code=code,
                    slot=slot,
                    both=len(pairs),
                    removed_only=int(b.net.isna().sum()),
                    added_only=int(b.net_ref.isna().sum()),
                    different_names=len(diff),
                    different_allocation=int(
                        (pairs.allocation_multiplier_ref != pairs.allocation_multiplier).sum()
                    ),
                    removed_mean=diff.net_ref.mean(),
                    added_mean=diff.net.mean(),
                    delta_mean=delta.mean(),
                    delta_median=delta.median(),
                    better=int((delta > 0).sum()),
                    worse=int((delta < 0).sum()),
                )
            )
    summary = pd.DataFrame(changes)
    summary.to_csv(OUT / "slot_attribution.csv", index=False)
    matrix = pd.DataFrame(returns)
    check(not matrix.isna().any().any(), "paired days")
    family = len(plans)
    test = stats.paired(matrix, family)
    for col in ["p_raw", "p_sharpe"]:
        test.loc[1:, col + "_holm"] = stats.holm(test[col].iloc[1:], family)
    sr = matrix.mean() / matrix.std() * np.sqrt(252)
    test["delta_sharpe"] = (sr - sr.loc[REF]).to_numpy()
    test.to_csv(OUT / "development_inference.csv", index=False)
    print(summary.to_string(index=False))
    print(
        test[
            [
                "code",
                "delta_sharpe",
                "delta_sharpe_low",
                "delta_sharpe_high",
                "p_sharpe_holm",
                "dsr",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
