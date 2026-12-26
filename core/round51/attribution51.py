"""Post-lock paired attribution on development accounts only. No refitting."""

import numpy as np
import pandas as pd
from study51 import OUT, V, D, LOCK, FIRST, KEYS, YEARS, check, read, sha, parquet


def effect(child, parent):
    a = child.sort_values(["batch", "tie"]).reset_index(drop=True)
    b = parent.sort_values(["batch", "tie"]).reset_index(drop=True)
    check(
        a[["scenario", "batch", "tie"]].equals(b[["scenario", "batch", "tie"]]),
        "unpaired rows",
    )
    metrics = ["annual", "sharpe", "dd", "ex3"] + list(map(str, YEARS))
    delta = a[metrics] - b[metrics]
    years = delta[list(map(str, YEARS))].mean()
    joint = (
        (delta.annual > 0) & (delta.sharpe > 0) & (delta.ex3 > 0) & (delta.dd >= -0.01)
    )
    return dict(
        paths=len(a),
        joint_paths=int(joint.sum()),
        annual_wins=int((delta.annual > 0).sum()),
        ex3_wins=int((delta.ex3 > 0).sum()),
        sharpe_wins=int((delta.sharpe > 0).sum()),
        dd_wins=int((delta.dd > 0).sum()),
        annual_delta_median=delta.annual.median(),
        annual_delta_p10=delta.annual.quantile(0.1),
        annual_delta_p90=delta.annual.quantile(0.9),
        positive_years=int((years > 1e-12).sum()),
        negative_years=int((years < -1e-12).sum()),
        **{"delta_" + k: v for k, v in years.items()},
    )


def main():
    lock = read(LOCK)
    for f, h in lock["artifacts"].items():
        check(sha(OUT / f) == h, "lock digest")
    df = pd.concat(
        [
            pd.read_csv(OUT / f, float_precision="round_trip", dtype={"factor": str})
            for f in lock["artifacts"]
            if f.endswith("_accounts.csv")
        ]
    )
    dates = parquet(D / "base.parquet", KEYS, FIRST).trade_date
    parts = []
    for f in lock["artifacts"]:
        if not f.endswith("_training.csv"):
            continue
        training = pd.read_csv(OUT / f)
        for r in training.loc[training.backoff].itertuples():
            parent = r.code[0] + "_BASE_" + r.code[-2:]
            ix = dates.dt.year.eq(r.year).to_numpy()
            check(
                np.array_equal(
                    np.load(V / r.code / "rank.npy")[:, ix],
                    np.load(V / parent / "rank.npy")[:, ix],
                ),
                "cold start",
            )
    groups = df.groupby(["code", "scenario"])
    for rec in lock["matched_deltas"]:
        code, parent, mode = rec["code"], rec["parent"], rec["scenario"]
        parts.append(
            dict(
                code=code,
                parent=parent,
                scenario=mode,
                **effect(
                    groups.get_group((code, mode)), groups.get_group((parent, mode))
                ),
            )
        )
    pd.DataFrame(parts).to_csv(OUT / "paired_effects.csv", index=False)
    rows = []
    for rec in lock["ranking"]:
        left, right = rec["code"], rec["parent"]

        def picks(code):
            return pd.read_parquet(
                V / code / "b3/picks.parquet", columns=["signal_date", "instrument_id"]
            )

        a, b = picks(left), picks(right)
        check(a.signal_date.equals(b.signal_date) and len(a) == 3 * 1456, "picks")
        changed = (a.instrument_id != b.instrument_id).to_numpy().reshape(-1, 3)
        common = (
            a.merge(b, how="inner", validate="1:1")
            .groupby("signal_date")
            .size()
            .reindex(a.signal_date.unique(), fill_value=0)
        )
        rows.append(
            dict(
                code=left,
                days=len(common),
                top1_changed=int(changed[:, 0].sum()),
                any_rank_changed=int(changed.any(1).sum()),
                basket_changed=int((common < 3).sum()),
                seats_changed=int((3 - common).sum()),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "ten_seed_picks.csv", index=False)
    # Aggregate only the tested, matched configurations of each field.
    pairs = pd.DataFrame(lock["ranking"])
    pairs["factor"] = pairs.code.str[2:-3]
    cols = ["min_delta_annual", "min_delta_sharpe", "min_delta_ex3", "min_delta_dd"]
    agg = pairs.groupby("factor").agg(
        tested=("code", "size"),
        passes90=("original_pass", "sum"),
        passes10=("ten_pass", "sum"),
        both=("eligible", "sum"),
        clock=("clock", "all"),
        **{"median_" + c: (c, "median") for c in cols},
    )
    agg.sort_values(["both", "passes90", "passes10"], ascending=False).to_csv(
        OUT / "by_factor.csv"
    )


if __name__ == "__main__":
    main()
