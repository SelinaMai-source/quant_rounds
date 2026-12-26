"""Describe realized tails on the sealed ten-seed paths. No changes to admission or trades."""

import numpy as np
import pandas as pd
from study50 import OUT, V, D, LOCK, FIRST, KEYS, check, read, sha
from common import parquet


def losses(folder, code):
    t = pd.read_parquet(folder / "trades.parquet")
    r = pd.read_parquet(folder / "rejections.parquet")
    gain = (t.sell_proceeds + t.cash_dividend) / t.buy_cost - 1
    worst = t.loc[gain.idxmin()]
    blocked = r[
        r.instrument_id.eq(worst.instrument_id)
        & r.execution_date.between(
            worst.entry_date, worst.actual_exit_date, inclusive="neither"
        )
    ]
    return dict(
        code=code,
        completed=len(t),
        loss_below_minus_50=int((gain < -0.5).sum()),
        worst_net=gain.min(),
        signal=worst.signal_date.date(),
        entry=worst.entry_date.date(),
        exit=worst.actual_exit_date.date(),
        paused=int(blocked.reason.eq("paused").sum()),
        limit_down=int(blocked.reason.eq("one_price_limit_down").sum()),
    )


def main():
    lock = read(LOCK)
    for name, digest in lock["artifacts"].items():
        check(sha(OUT / name) == digest, name)
    keys = parquet(D / "base.parquet", KEYS, FIRST)
    rows = keys.trade_date.dt.year.eq(2018).to_numpy()
    results = []
    for cohort in ["local", "external"]:
        design = read(OUT / f"{cohort}_design.json")
        if not design:
            continue
        folds = pd.read_csv(OUT / f"{cohort}_training.csv")
        for code in design:
            if folds.loc[folds.code.eq(code) & folds.year.eq(2018), "backoff"].item():
                parent = code[0] + "_BASE_" + code[-2:]

                def scores(k):
                    return np.load(V / k / "rank.npy")[:, rows]

                check(np.array_equal(scores(code), scores(parent)), "cold-start replay")
            results.append(losses(V / code / "b6", code))
    pd.DataFrame(results).to_csv(OUT / "ten_seed_tail.csv", index=False)


if __name__ == "__main__":
    main()
