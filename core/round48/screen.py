"""Training-only projection on 14 existing covariates. Evaluate the frozen 2/3 pair."""

import pandas as pd
import numpy as np
from core.round44.screen import center, daily_cor
from .features import SIGNS
from .contract import (
    END,
    FIELDS,
    H,
    KEYS,
    OUT,
    CODES,
    YEARS,
    check,
    dev,
    freeze,
    n,
    sha,
    FLAGS,
)


def compare(rows, reference):
    z = rows.join(reference, how="left")
    left = z.loc[z.pos.eq(2)].droplevel(1)
    right = z.loc[z.pos.eq(3)].droplevel(1)
    p = left.join(right, how="inner", rsuffix="_other").dropna(
        subset=["x", "x_other", "y", "y_other"]
    )
    p = p.loc[p.y.ne(p.y_other)]
    delta = (p.x - p.x_other) * np.sign(p.y - p.y_other)
    return len(p), float((delta.gt(0).astype(float) + 0.5 * delta.eq(0)).mean())


def eligible(v):
    return (
        v["max_corr"] < 0.60
        and v["positive_years"] >= 4
        and v["residual_ic"] > 0
        and v["boundary"] > 0.51
    )


def choices(rows):
    def pick(owner):
        return [
            v["name"]
            for v in sorted(
                rows,
                key=lambda r: (
                    -r["positive_years"],
                    -r["residual_ic"],
                    -r["boundary"],
                    r["name"],
                ),
            )
            if v["pass"] and v["source"] == owner
        ]

    x = pick("own")
    y = pick("external")
    all_pass = x + y
    return [
        dict(code=code, remove=drop, inputs=ls, status="REGISTERED" if ls else "BLOCKED")
        for code, drop, ls in zip(
            CODES,
            ["g1_ret_5", "h1_last15m_volume_ratio", "g1_ret_5", "g1_ret_5"],
            [x[:1], x[:1], y[:1], all_pass if len(all_pass) >= 2 else []],
            strict=True,
        )
    ]


def aggregate(factors, ids):
    block = factors[ids]
    if len(ids) == 1:
        return block.iloc[:, 0].rename("micro")
    check(len(ids) > 1, "no composite inputs")
    return block.groupby(level=0).rank(pct=True).mean(axis=1, skipna=False).rename("micro")


def oriented():
    v = dev("values").set_index(KEYS)
    return v.mul(pd.Series({k: SIGNS.get(k, 1) for k in v}), axis=1)


def run():
    check(not (OUT / "development_lock.json").exists(), "development locked")
    factors = oriented()
    train = dev("train")
    forecast = dev("forecast").merge(dev("labels"), on=KEYS, how="left", validate="1:1")
    original = n.order(dev("old_pre_risk_fused"))
    original["pos"] = original.groupby("signal_date").cumcount() + 1
    positions = original.rename(columns={"signal_date": "trade_date"}).set_index(KEYS).pos
    forecast = forecast.set_index(KEYS).loc[positions.index].sort_index()
    check(forecast.d1_open_gap.ge(n.GAP_FLOOR).all(), "gap mask")
    check(forecast[H.label_end_column].dropna().le(END).all(), "future outcome")
    xs = factors.reindex(forecast.index)
    coverage = xs.notna().groupby(xs.index.get_level_values(0).year).mean()
    coverage.to_csv(OUT / "coverage.csv")
    partial = []
    for year in YEARS:
        prior = n.baseline.fit_panel(H, train, year)
        check(prior[H.label_end_column].max() < pd.Timestamp(year, 1, 1), "training label")
        prior = prior.loc[prior.d1_open_gap.ge(n.GAP_FLOOR)].set_index(KEYS)
        test = forecast.loc[forecast.index.get_level_values(0).year == year]

        def ranks(frame):
            return center(frame, frame.index.get_level_values(0))

        x = ranks(prior[FIELDS])
        z = factors.reindex(prior.index)
        a = ranks(test[FIELDS])
        g = ranks(xs.loc[test.index])
        # Learn a separate projection for each availability mask; no fitting on test days.
        out = pd.DataFrame(index=test.index)
        for k in z:
            present = z[k].notna()
            beta = (
                np.linalg.lstsq(x.loc[present], ranks(z[[k]])[k].loc[present], rcond=1e-10)[0]
                if present.any()
                else np.full(len(FIELDS), np.nan)  # no historical estimate, not a positive year
            )
            out[k] = (g[k] - a @ beta).where(xs.loc[test.index, k].notna())
        partial.append(out)
    label = forecast[H.target]
    daily = daily_cor(pd.concat(partial).sort_index(), label)
    annual = daily.groupby(daily.index.year).mean()
    annual.to_csv(OUT / "annual_residual_rankic.csv")
    corr = pd.DataFrame({c: daily_cor(xs, forecast[c]).mean() for c in FIELDS})
    corr.to_csv(OUT / "correlations.csv")
    rows = []
    for k in xs:
        count, hit = compare(pd.DataFrame({"x": xs[k], "y": label}), positions)
        m = corr.loc[k].abs()
        row = dict(
            name=k,
            source="own" if k in SIGNS else "external",
            orientation=SIGNS.get(k, 1),
            coverage=xs[k].notna().mean(),
            max_corr=m.max(),
            nearest=m.idxmax(),
            residual_ic=daily[k].mean(),
            positive_years=int((annual[k] > 0).sum()),
            pairs=count,
            boundary=hit,
        )
        row["pass"] = eligible(row)
        rows.append(row)
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "screen.csv", index=False)
    plans = choices(rows)
    freeze(
        OUT / "frozen_manifest.json",
        dict(
            **FLAGS,
            baseline=n.CANDIDATE_CODE,
            registry=plans,
            data=sha(OUT / "data_audit.json"),
            protocol=sha(OUT / "protocol.json"),
            screen=sha(OUT / "screen.csv"),
            ten_hash=sha(OUT / "private/development/ten.parquet"),
            ten_features=list(n.HEADS["ten"].features),
            five_features=FIELDS,
            n_registered=sum(bool(p["inputs"]) for p in plans),
        ),
    )
    print(scores.to_string(index=False), plans, flush=True)


if __name__ == "__main__":
    run()
