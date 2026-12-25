"""Materialize development inputs only. No return labels on prediction-only years."""

from pathlib import Path
import pandas as pd
from common import (
    BASES,
    BOTH,
    DIMS,
    END,
    FIRST,
    FLOW,
    KEYS,
    OUT,
    PARAM,
    PORT,
    SEEDS,
    TIES,
    U,
    V,
    check,
    load_spec,
    parquet,
    read,
    seal,
    sha,
)


def prepare(ext):
    spec = load_spec()
    fields = read(U / "fields.json")
    check(fields == spec["fields"] and len(fields) == 23, "frozen inputs")
    src = U / "pool_to2025.parquet"
    # The sealed panel is an opaque external input, never imported code.
    path = ext / "F20.parquet"
    check(
        not path.stat().st_mode & 0o222 and sha(path) == read(ext / "F20.json")["sha256"],
        "F20 identity",
    )
    f20 = pd.read_parquet(path, filters=[("date", "<=", END)])
    check(
        list(f20.columns) == ["date", "instrument_id", "value"] and f20.date.max() <= END,
        "F20 schema",
    )
    x = parquet(
        src, KEYS + [fields[i - 1] for i in [2, 15, 18]] + FLOW + ["g3_days_since_limit"]
    )
    x = x.rename(columns={fields[i - 1]: f"F{i:02d}" for i in [2, 15, 18]})
    x = x.merge(
        f20.rename(columns={"date": "trade_date", "value": "F20"}), on=KEYS, validate="1:1"
    )
    # Last training fold is 2023. No labels are read for 2023 or later exits.
    lab = pd.read_parquet(
        src,
        columns=KEYS + ["label_exit_rule_net", "actual_exit_date"],
        filters=[
            ("trade_date", "<", pd.Timestamp("2023-01-01")),
            ("actual_exit_date", "<", pd.Timestamp("2023-01-01")),
        ],
    )
    x = x.merge(lab, on=KEYS, how="left", validate="1:1")
    bars = parquet(PORT / "market.parquet", start=FIRST)
    dates = pd.DatetimeIndex(bars.trade_date.unique())
    check(len(dates) == 1457 and dates.max() == END and dates.min() == FIRST, "calendar")
    x = x[x.trade_date < END].reset_index(drop=True)
    q = x[x.trade_date >= FIRST].groupby("trade_date").size()
    check(q.index.equals(dates[:-1]) and q.min() >= 3, "U1 dates")
    models = {p: spec["model"][p] | dict(colsample_bynode=0.8) for p in ["P1", "P2"]}
    seal(
        OUT / "protocol.json",
        dict(
            bases=BASES,
            base_params=PARAM,
            intersection=BOTH,
            cross_check="BASE_AB separately under P1 and P2 against the same-parameter parent, diagnostic",
            training="last three calendar years, exit before January 1, 10 bins, min 2, 2015-17 warmup",
            input_order="frozen base columns, then appended in stage order; joint benchmark ordered by field ID",
            families=DIMS,
            dev=[FIRST, END],
            holdout=["2024-01-01", "2026-07-24"],
            correlation="max abs(mean daily pairwise Spearman) < 0.45, >=3 common stocks, finite valid days",
            accounts=dict(
                groups=3,
                models_per_group=50,
                ties=TIES,
                training_seeds=SEEDS,
                capital=300000,
                requirement="dd >= -0.35 and trimmed geometric annual ex3 > 0.10 per account",
            ),
            hurdle="strict positive delta in annual, Sharpe and ex3; DD loss <= 1pp; pass count >= 85",
            rank_order="90/90 first, then pass count, delta ex3, delta Sharpe, delta annual, ID ascending",
            stage2="best eligible four per base plus highest ranked passing feature in a different dimension for the same base; at most two; must improve both immediate parent and original base",
            admission="development gates plus PIT evidence, at most three by original-base ordering; T+1 same-open and unverified publication diagnostics cannot qualify",
            pressure="if selected only, buy +10/+20 bp and 50 within-date permutations of new inputs",
            policy=spec["policy"],
            execution=spec["execution"],
            models=models,
            xgb=spec["xgb"],
            historical_code=spec["code"],
            reference="R7_FS01122_DUAL90_10_CLEAN",
            PRODUCTION_CONFIG_CHANGED=False,
            AUTO_PROMOTE=False,
        ),
    )
    for df, name in [(x, "base"), (bars, "market")]:
        df.to_parquet(V / (name + ".parquet"), index=False)
    seal(
        OUT / "input_audit.json",
        dict(
            training_rows=len(x),
            dev_rows=int(q.sum()),
            dev_signal_dates=len(q),
            min_per_day=int(q.min()),
            market_rows=len(bars),
            market_end=bars.trade_date.max(),
            max_label_exit=lab.actual_exit_date.max(),
            sha256={p.name: sha(p) for p in [V / "base.parquet", V / "market.parquet", path]},
        ),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--external-factor-dir", type=Path, required=True)
    prepare(parser.parse_args().external_factor_dir)
