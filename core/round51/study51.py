"""Frozen native ranking study. Only development files and static policies are inputs."""

import numpy as np
import pandas as pd
from common import (
    TOP,
    ROOT,
    BASES,
    SEEDS,
    TIES,
    YEARS,
    KEYS,
    FIRST,
    END,
    read,
    sha,
    check,
    seal,
    parquet,
)
from screen import daily

OUT = ROOT / "result/round51"
V = OUT / "private"
D = TOP / "research/round49_additive_core_expansion/result/round49/private"
PRIOR = ROOT / "result/round49"
P50 = TOP / "research/round50_simple_new_factors/result/round50/private"
PLAN = OUT / "protocol.json"
LOCK = OUT / "development_lock.json"
MODELS = read(PRIOR / "protocol.json")["models"]
TEN = SEEDS[:10]
WIDE = "23f0b634 60186737 b940d799 50b102cc e802bbf0 dee45b87 d4632b03 39b60f90 cd42c81d d81bb566 75c91d73 aeba1867 f53de749".split()
EARLY = ["cd3ec38b", "c5647e97", "295ee002"]
DAILY = ["down_p60", "hhi_pre20", "turn_p5", "impact_p20"]
RECENT = [
    "dist_to_120d_high",
    "hist_limit_cnt_120d",
    "hist_limit_premium_250d",
    "vol_ratio_5_60",
]
ALT = [
    "lhb_net_buy_ratio",
    "lhb_inst_net_ratio",
    "lhb_buy1_conc",
    "margin_net_buy_ratio",
    "margin_bal_chg_5d",
]
CORE = ["F02", "F15", "F18", "F20"]


def freeze():
    src = read(PRIOR / "input_audit.json")["sha256"]
    files = {k: src[k] for k in ["base.parquet", "market.parquet"]}
    for k, v in files.items():
        check(sha(D / k) == v, k)
    seal(
        PLAN,
        dict(
            parent="e8e9ee1",
            dev=[FIRST, END],
            training="Three previous calendar years, exits mature before Jan 1. 2015-17 training warmup only.",
            profile=MODELS,
            bases=BASES,
            raw_development=files,
            years=YEARS,
            seeds=SEEDS,
            ties=TIES,
            pool1=WIDE + EARLY + DAILY + RECENT,
            pool2=ALT,
            new="All newly approved externally replayed series if delivered, subject to the same screens.",
            production_inputs="No next open or future gap predictor. Original event universe. No extra trade filters.",
            gate="Per base max abs(mean daily Spearman) < .45 on >=3 jointly observed names, separate ranks. Require three valid estimates.",
            missing="Retain missing values. No training variance of fourth field in a fold: identical parent for that fold.",
            original="3 blocks of 50 seeds x 30 paired tie streams. Equal mean metrics. Absolute pass dd>=-.35 and ex3>.10",
            ten="First ten mean daily midranks, ascending instrument_id on ties. One deterministic account, same absolute pass.",
            screening="Per matched base/profile require annual, Sharpe, ex3 strictly higher; dd >= parent - .01; absolute passes >= parent in BOTH original and ten. Unverified clocks are diagnostic only.",
            selection=[
                "minimum delta ex3 descending",
                "minimum delta Sharpe descending",
                "minimum delta annual descending",
                "code ascending",
            ],
            validation=dict(
                maximum=3,
                window=["2024-01-01", "2026-07-24"],
                procedure="After separate lock commit only. Once per approved model, paired parent, both seed modes, same 3-year rolling training and execution policy. No tuning.",
            ),
            PRODUCTION_CONFIG_CHANGED=False,
            AUTO_PROMOTE=False,
        ),
    )


def base():
    cfg = read(PLAN)
    check(
        cfg["seeds"] == SEEDS
        and cfg["profile"] == MODELS
        and sha(D / "base.parquet") == cfg["raw_development"]["base.parquet"],
        "protocol",
    )
    x = parquet(
        D / "base.parquet", KEYS + CORE + ["actual_exit_date", "label_exit_rule_net"]
    )
    check(
        len(x) == 77179
        and x.trade_date.max() < END
        and x.actual_exit_date.max().year <= 2022,
        "universe or maturity",
    )
    return x


def design(x, stage, names):
    dev = x[x.trade_date >= FIRST]
    tested = {}
    screen = []
    for key, cols in BASES.items():
        for col in ([None] if stage == "archive" else []) + names:
            if col:
                part = [daily(dev, col, c) for c in cols]
                ok = all(abs(c["mean_spearman"]) < 0.45 for c in part)
                screen.extend(
                    dict(**c, base=key, covered=int(dev[col].count()), eligible=ok)
                    for c in part
                )
                if not ok:
                    continue
            for p in MODELS:
                tested[f"{key}_{col or 'BASE'}_{p}"] = (
                    p,
                    cols + ([col] if col else []),
                )
    if screen:
        pd.DataFrame(screen).to_csv(OUT / f"{stage}_correlation.csv", index=False)
    seal(OUT / f"{stage}_design.json", tested)
    return tested


def ensemble(ranks, dates):
    n = pd.Series(dates).groupby(dates).transform("size").to_numpy()
    check(
        ranks.shape == (10, len(n)) and np.isfinite(ranks).all(),
        "ten complete seeds required",
    )
    twice = 2 * ranks * n
    check(np.allclose(twice, np.rint(twice), rtol=0, atol=1e-7), "daily ranks")
    return np.rint(twice).sum(axis=0) / (20 * n)


def gates(c, p):
    return {k: bool(c[k] > p[k]) for k in ["annual", "sharpe", "ex3"]} | {
        "dd": bool(c["dd"] >= p["dd"] - 0.01)
    }


if __name__ == "__main__":
    freeze()
