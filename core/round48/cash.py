"""Non-additive trade diagnostics; both sides use their own entry-day exposure."""

import pandas as pd
import numpy as np
from .contract import OUT, P, REF, END, check, load


def cash(code):
    t = pd.read_parquet(P / "books" / f"{code}_0" / "2018-2023-trades.parquet")
    check(t.actual_exit_date.le(END).all(), "development only")
    t["slot"] = (t.target_name_budget / t.entry_portfolio_nav / t.allocation_multiplier).round(
        2
    )
    check(t.slot.isin([0.30, 0.10]).all(), "rank identity")
    t["normalised"] = (t.sell_proceeds + t.cash_dividend - t.buy_cost) / t.entry_portfolio_nav
    t["net"] = (t.sell_proceeds + t.cash_dividend - t.buy_cost) / t.buy_cost
    return t.set_index(["signal_date", "slot"], verify_integrity=True)[
        ["instrument_id", "normalised", "net"]
    ]


def main():
    base = cash(REF)
    rows = []
    for r in load(OUT / "frozen_manifest.json")["registry"]:
        if not r["inputs"]:
            continue
        code = r["code"]
        f = cash(code).join(base, how="outer", rsuffix="_ref")
        f["type"] = np.select(
            [f.net.isna(), f.net_ref.isna(), f.instrument_id.eq(f.instrument_id_ref)],
            ["R7_only", "new_only", "same"],
            default="switched",
        )
        for name, g in f.groupby("type"):
            rows.append(
                dict(
                    code=code,
                    group=name,
                    observations=len(g),
                    base_net=g.net_ref.mean(),
                    new_net=g.net.mean(),
                    exposure_difference=g.normalised.sum() - g.normalised_ref.sum(),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "completed_trades.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
