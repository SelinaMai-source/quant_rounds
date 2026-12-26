"""Precommitted population, inputs and selection rules for the fixed rank ensembles."""

from pathlib import Path
import re
import stat
import pyarrow.parquet as pq

import numpy as np
import pandas as pd
from common import (
    TOP,
    ROOT,
    OUT as PRIOR,
    TIES,
    SEEDS,
    YEARS,
    FIRST,
    END,
    KEYS,
    BASES,
    check,
    sha,
    read,
    seal,
    parquet,
)
from screen import daily
from simple_daily import FIELDS

OUT = ROOT / "result/round50"
V = OUT / "private"
D = TOP / "research/round49_additive_core_expansion/result/round49/private"
MODELS = read(PRIOR / "protocol.json")["models"]

LOCAL = FIELDS + ["seal_vol_decay", "reseal_max_dd", "up_down_min_vol_ratio"]
CORE = ["F02", "F15", "F18", "F20"]
PLAN = OUT / "protocol.json"
LOCK = OUT / "development_lock.json"
TEN = SEEDS[:10]


def freeze():
    hashes = read(PRIOR / "input_audit.json")["sha256"]
    inputs = {k: hashes[k] for k in ["market.parquet", "base.parquet"]}
    for name, value in inputs.items():
        check(sha(D / name) == value, name)
    for k in ["simple_daily", "simple_micro"]:
        record = read(OUT / (k + "_audit.json"))
        check(
            record.get("base", record.get("input_sha256")) == inputs["base.parquet"],
            "alignment",
        )
        check(sha(V / (k + ".parquet")) == record["sha256"], "built input")
        inputs[k + ".parquet"] = record["sha256"]
    seal(
        PLAN,
        dict(
            parent="883b525",
            reference="R7_FS01122_DUAL90_10_CLEAN",
            policy="U1 frozen Top3, same clocks, native account, as in 49",
            inputs=inputs,
            models=MODELS,
            base=BASES,
            seeds=SEEDS,
            ties=TIES,
            years=YEARS,
            training="3 prior calendar years. Exit known before January 1. Daily deciles.",
            dev_end=str(END.date()),
            pool="No opening fields as predictors. No new rules. Retain missing values.",
            candidates=LOCAL,
            external="All unique admitted signed three-column files including historical comparator, no formula or source.",
            unlearnable="Fit the identical parent when no variation of the extra field is available in a training fold.",
            screen="For all four base columns require |mean daily Spearman| < .40; rerank >=3 common names; no unobserved pairs",
            scenarios=dict(
                three="First three individual seeds, each with 30 tie streams",
                original="3 contiguous batches of 50 seeds, each with 30 tie streams; exact parent reproduction",
                ten="First ten seeds, daily mean midrank, deterministic instrument order",
            ),
            accounts="Geometric annual ex3 >10% and DD >= -35%. Rates compared within each matching 90-account panel.",
            decision="Both 90-account panels must strictly improve mean annual, Sharpe, ex3 and pass count; dd >= parent.dd - .01. Ten-seed path must confirm annual, Sharpe, ex3 and dd. Same profile, same base.",
            order=[
                "original delta_ex3 descending",
                "original delta_sharpe descending",
                "original delta_annual descending",
                "code ascending",
            ],
            evaluation=dict(
                maximum=3,
                start="2024-01-01",
                end="2026-07-24",
                extra_buy_bp=[0, 20],
                method="single opening of fixed ten-seed implementation; 3 prior mature years rolled on Jan 1, same feature set, same params; compare frozen benchmark",
            ),
            PRODUCTION_CONFIG_CHANGED=False,
            AUTO_PROMOTE=False,
        ),
    )


def base_panel():
    cfg = read(PLAN)
    check(
        cfg["candidates"] == LOCAL
        and cfg["seeds"] == SEEDS
        and cfg["ties"] == TIES
        and cfg["models"] == MODELS,
        "protocol",
    )
    check(sha(D / "base.parquet") == cfg["inputs"]["base.parquet"], "base hash")
    x = parquet(D / "base.parquet", KEYS + CORE + ["actual_exit_date", "label_exit_rule_net"])
    check(
        len(x) == 77179
        and x.trade_date.max() < END
        and x.actual_exit_date.dropna().max().year <= 2022,
        "time lock",
    )
    for k in ["simple_daily.parquet", "simple_micro.parquet"]:
        check(sha(V / k) == cfg["inputs"][k], k)
        z = parquet(V / k)
        check(x[KEYS].equals(z[KEYS]), "alignment")
        x = x.join(z.drop(columns=KEYS))
    return x


def readonly(p):
    check(
        not p.is_symlink() and p.is_file() and stat.S_IMODE(p.stat().st_mode) == 0o444,
        "read-only file required",
    )


def external(path):
    check(
        not path.is_symlink()
        and path.is_dir()
        and not path.stat().st_mode & 0o222
        and not path.resolve().is_relative_to(ROOT),
        "outside read-only directory required",
    )
    manifest = path / "manifest.json"
    readonly(manifest)
    files = read(manifest)["factors"]
    names = [f["short_id"] for f in files]
    check(
        len(set(names)) == len(names) and all(re.fullmatch("[0-9a-f]{8}", s) for s in names),
        "unique ids",
    )
    files = sorted(files, key=lambda r: (r["short_id"] != "6dada59b", r["short_id"]))
    panels = {}
    hashes = {}
    for f in files:
        name = f["short_id"]
        check(
            Path(f["file"]).name == f["file"] and f["oriented"] is True,
            "flat oriented value file",
        )
        p = path / f["file"]
        readonly(p)
        check(sha(p) == f["sha256"], "value digest")
        pf = pq.ParquetFile(p)
        check(pf.schema_arrow.names == ["date", "instrument_id", "value"], "schema")
        for i in range(pf.num_row_groups):
            stats = pf.metadata.row_group(i).column(0).statistics
            check(
                stats
                and stats.has_min_max
                and pd.Timestamp(stats.min) >= FIRST
                and pd.Timestamp(stats.max) <= END,
                "time lock",
            )
        a = pf.read().to_pandas()
        check(
            list(a) == ["date", "instrument_id", "value"]
            and not a.empty
            and not a[["date", "instrument_id"]].isna().any().any(),
            "schema",
        )
        a["date"] = pd.to_datetime(a.date)
        check(
            a.date.le(END).all()
            and a.date.dt.normalize().equals(a.date)
            and not a.duplicated(["date", "instrument_id"]).any()
            and a.value.notna().any()
            and np.isfinite(a.value.dropna()).all(),
            "external time or unique key",
        )
        panels[name] = a.rename(columns={"date": "trade_date", "value": name})
        hashes[name] = f["sha256"]
    return panels, dict(manifest=sha(manifest), hashes=hashes)


def configure(x, columns, stage):
    dev = x[x.trade_date >= FIRST]
    specs = {}
    screening = []
    for col in ([None] if stage == "local" else []) + list(columns):
        if col is not None:
            corr = [daily(dev, col, c) for c in CORE]
            ok = all(abs(c["mean_spearman"]) < 0.40 for c in corr)
            screening.extend(
                dict(**c, covered=int(dev[col].count()), eligible=ok) for c in corr
            )
            if not ok:
                continue
        for key, cols in BASES.items():
            for profile in MODELS:
                code = f"{key}_{col or 'BASE'}_{profile}"
                specs[code] = (profile, cols + ([col] if col else []))
    if screening:
        pd.DataFrame(screening).to_csv(OUT / f"{stage}_correlation.csv", index=False)
    seal(OUT / f"{stage}_design.json", specs)
    return specs


def ensemble(ranks, dates):
    n = pd.Series(dates).groupby(dates).transform("size").to_numpy()
    check(
        ranks.shape == (10, len(n)) and np.isfinite(ranks).all(), "ten complete seeds required"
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
