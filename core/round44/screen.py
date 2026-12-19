"""Frozen, annual, mature-label residuals and head-of-list discrimination."""

import hashlib
import json
import re
import stat
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from core.round30_r7_v1.baseline import fit_panel

from .native import CUT, GAP_FLOOR, HEADS, KEYS, PREFIX, PRIOR, REPO, SOURCE, require

OUT = REPO / "result/round44"
WORK = OUT / "private"
START = pd.Timestamp("2015-01-01")
YEARS = range(2018, 2024)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def readonly(path):
    require(
        not path.is_symlink() and path.is_file() and stat.S_IMODE(path.stat().st_mode) == 0o444,
        "Expected a sealed regular file",
    )


def external(folder, end):
    require(
        not folder.is_symlink() and folder.is_dir() and not (folder.stat().st_mode & 0o222),
        "Unsealed export",
    )
    manifest = folder / "manifest.json"
    readonly(manifest)
    info = json.loads(manifest.read_bytes())
    require(
        info["train_end"] == "2021-12-31"
        and info["validation_end"] == "2023-12-31"
        and info["last"] == str(CUT.date())
        and info["first"] == "2018-01-02",
        "Unexpected training or replay window",
    )
    require(
        {p.name for p in folder.iterdir()}
        == {"manifest.json", *(i["file"] for i in info["files"])},
        "Extra files",
    )
    require(
        0 < info["transport_attempts"] <= 400
        and info["candidate_attempts"] >= info["slots"] >= len(info["files"]),
        "Invalid trial ledger",
    )
    data = {}
    for item in info["files"]:
        k = item["id"]
        require(
            re.fullmatch("[0-9a-f]{16}", k)
            and item["file"] == k + ".parquet"
            and k not in data,
            "Unsafe or repeated ID",
        )
        p = folder / item["file"]
        readonly(p)
        require(sha(p) == item["sha256"], "Export hash mismatch")
        meta = pq.ParquetFile(p)
        require(
            meta.schema_arrow.names == ["date", "instrument_id", "value"]
            and meta.metadata.num_rows == item["rows"],
            "Invalid export schema",
        )
        df = pd.read_parquet(p, filters=[("date", "<=", end)]).rename(
            columns={"date": "trade_date"}
        )
        require(
            not df[KEYS].isna().any().any()
            and not df.duplicated(KEYS).any()
            and df.trade_date.min() == pd.Timestamp(info["first"])
            and df.trade_date.max() == end
            and df.trade_date.eq(df.trade_date.dt.normalize()).all()
            and pd.api.types.is_float_dtype(df.value)
            and not np.isinf(df.value).any(),
            "Malformed observations",
        )
        if end == CUT:
            require(
                len(df) == item["rows"] and df.value.count() == item["valid"],
                "Incomplete replay",
            )
        s = df.set_index(KEYS).value.sort_index()
        if data:
            require(s.index.equals(next(iter(data.values())).index), "Inconsistent panel")
        data[k] = s
    return pd.DataFrame(data).add_prefix("ext_"), info


def factors(folder, end):
    require(end in (PREFIX, CUT), "Wrong vintage")
    name = "dev" if end == PREFIX else "full"
    raw = pd.read_parquet(WORK / f"features_{name}.parquet").rename(
        columns={"signal_date": "trade_date"}
    )
    require(
        raw.trade_date.max() <= end and not raw.duplicated(KEYS).any(), "Wrong local vintage"
    )
    raw = raw.loc[raw.trade_date.ge(START)].set_index(KEYS).sort_index()
    ext, info = external(folder, end)
    require(len(ext) > 0, "No external library")
    idx = raw.index[raw.index.get_level_values(0).year >= 2018]
    match = pd.Series(idx.isin(ext.index), index=idx.get_level_values(0).year)
    coverage = match.groupby(level=0).agg(["size", "sum", "mean"])
    require(
        list(coverage.index) == list(range(2018, end.year + 1)) and coverage["sum"].gt(0).all(),
        "Missing annual key intersection",
    )
    info["overlap"] = {
        str(y): {"candidate_keys": int(row["size"]), "matched": int(row["sum"])}
        for y, row in coverage.iterrows()
    }
    frame = raw.join(ext, validate="one_to_one")
    require(not np.isinf(frame.to_numpy(dtype=float)).any(), "Nonfinite factors")
    return frame.astype(float), info


def center(x, dates):
    ranks = x.groupby(dates, sort=False).rank(pct=True)
    return (ranks - ranks.groupby(dates, sort=False).transform("mean")).fillna(0.0)


def daily_cor(x, y):
    """Re-rank pairwise common observations each day, then average days equally."""
    z = x.where(y.notna(), axis=0)
    other = pd.DataFrame(
        np.broadcast_to(y.to_numpy(dtype=float, na_value=np.nan)[:, None], x.shape),
        index=x.index,
        columns=x.columns,
    ).where(z.notna())

    def rank(a):
        r = a.groupby(level=0).rank()
        return r - r.groupby(level=0).transform("mean")

    a, b = rank(z), rank(other)
    v = (a * a).groupby(level=0).sum() * (b * b).groupby(level=0).sum()
    return ((a * b).groupby(level=0).sum() / np.sqrt(v.where(v > 0))).where(
        z.groupby(level=0).count() >= 3
    )


def fold(head, raw, end, *, diagnose=False):
    fields = list(head.features)
    pred = pd.read_parquet(
        SOURCE / f"private/scopes/{head.name}_base.parquet",
        columns=["signal_date", "instrument_id"],
        filters=[("signal_date", "<", end)],
    ).rename(columns={"signal_date": "trade_date"})
    outcomes = [head.target, head.label_end_column]
    columns = KEYS + fields

    def read(part, cols, cut):
        return pd.read_parquet(
            SOURCE / f"data/{head.name}_{part}.parquet",
            columns=cols,
            filters=[("trade_date", "<", cut)]
            + ([(head.label_end_column, "<", cut)] if part == "train" else []),
        )

    fit = read("train", columns + outcomes, pd.Timestamp(end.year, 1, 1))
    test = pred.merge(
        read("candidates", columns, end),
        on=KEYS,
        validate="one_to_one",
    )
    if diagnose:
        require(end == PREFIX, "Labels are development-only")
        labels = pd.read_parquet(
            SOURCE / f"data/{head.name}_candidates.parquet",
            columns=KEYS + outcomes,
            filters=[("trade_date", "<", end), (head.label_end_column, "<=", end)],
        )
        test = test.merge(labels, on=KEYS, how="left", validate="one_to_one")
    require(len(test) == len(pred), "Base coverage changed")
    test = test.loc[test.d1_open_gap.ge(GAP_FLOOR)]

    def inputs(u):
        u = u.set_index(KEYS)
        values = raw.reindex(u.index)
        days = u.index.get_level_values(0)
        return (
            center(u[fields], days).to_numpy(dtype=float),
            center(values, days).to_numpy(),
            values,
        )

    all_delta = []
    details = []
    for year in range(2018, end.year + 1):
        train = fit_panel(head, fit, year)
        require(train[head.label_end_column].max() < pd.Timestamp(year, 1, 1), "Immature label")
        train = train.loc[train.d1_open_gap.ge(GAP_FLOOR)]
        forecast = test.loc[test.trade_date.dt.year.eq(year)]
        x, z, hist = inputs(train)
        f, g, observed = inputs(forecast)
        y = center(train[head.target], train.trade_date).to_numpy(dtype=float)
        beta = np.linalg.lstsq(x, z, rcond=1e-10)[0]
        a, b = z - x @ beta, g - f @ beta
        slope = (a.T @ y) / ((a * a).sum(axis=0) + 0.01 * len(y))
        partial = pd.DataFrame(b, index=observed.index, columns=raw.columns).where(
            observed.notna()
        )
        delta = (partial * slope).fillna(0.0)
        all_delta.append(delta)
        if diagnose:
            labels = forecast.set_index(KEYS)
            target = labels[head.target].where(labels[head.label_end_column].le(end))
            ic = daily_cor(partial, target)
            signed = daily_cor(delta.where(observed.notna()), target)
            for idx, k in enumerate(raw):
                details.append(
                    {
                        "head": head.name,
                        "year": year,
                        "factor": k,
                        "fit_count": len(train),
                        "mature_by": str(train[head.label_end_column].max().date()),
                        "observed_train": int(hist[k].count()),
                        "slope": slope[idx],
                        "residual_rank_ic": ic[k].mean(),
                        "oriented_rank_ic": signed[k].mean(),
                        "valid_days": int(signed[k].count()),
                    }
                )
    return pd.concat(all_delta).sort_index(), details


def paired_hits(scores, labels, ranks):
    """Evaluate original slots before deleting missing outcomes. Never promote an alternate name."""
    require(
        scores.index.equals(labels.index) and labels.index.equals(ranks.index),
        "Head index mismatch",
    )
    head = scores.loc[ranks.le(5)]
    samples = []
    for lag in range(1, 5):
        y = labels.reindex(head.index)
        dy = y - y.groupby(level=0, sort=False).shift(-lag)
        dx = head - head.groupby(level=0, sort=False).shift(-lag)
        ok = dy.notna() & dy.ne(0.0)
        hits = (np.sign(dx).mul(np.sign(dy), axis=0) + 1.0) / 2.0
        valid = hits.loc[ok].copy()
        valid.index = pd.MultiIndex.from_arrays(
            [
                valid.index.get_level_values(0),
                ranks.loc[valid.index],
                ranks.loc[valid.index] + lag,
            ],
            names=["date", "i", "j"],
        )
        samples.append(valid)
    return pd.concat(samples).sort_index()


def diagnostics(raw):
    require(raw.index.get_level_values(0).max() <= PREFIX, "Development panel only")
    parts = {}
    rows = []
    for h in HEADS.values():
        parts[h.name], detail = fold(h, raw, PREFIX, diagnose=True)
        rows.extend(detail)
    detail = pd.DataFrame(rows)
    ref = pd.read_parquet(
        SOURCE / f"private/strategies/{PRIOR}/pre_risk_fused.parquet",
        filters=[("signal_date", "<", PREFIX)],
    )
    ref = (
        ref.sort_values(
            ["signal_date", "score", "instrument_id"], ascending=[True, False, True]
        )
        .rename(columns={"signal_date": "trade_date"})
        .set_index(KEYS)
    )
    ranks = ref.groupby(level=0).cumcount() + 1
    five, ten = HEADS["five"], HEADS["ten"]

    def candidate(h, fields):
        return (
            pd.read_parquet(
                SOURCE / f"data/{h.name}_candidates.parquet",
                columns=KEYS + fields,
                filters=[("trade_date", "<", PREFIX)]
                + ([(h.label_end_column, "<=", PREFIX)] if h.target in fields else []),
            )
            .set_index(KEYS)
            .reindex(ref.index)
        )

    base = candidate(five, list(five.features))
    label = candidate(ten, [ten.target, ten.label_end_column])
    y = label[ten.target].where(label[ten.label_end_column].le(PREFIX))
    factors = raw.reindex(ref.index)
    corr = pd.DataFrame({k: daily_cor(factors, base[k]).mean() for k in base})

    def scale(v):
        require(v.index.equals(ref.sort_index().index), "Different prediction universe")
        sd = v.groupby(level=0).transform("std")
        return (0.02 * v / sd.where(sd > 1e-8)).fillna(0).clip(-0.06, 0.06).reindex(ref.index)

    score = 0.1 * scale(parts["five"]) + 0.9 * scale(parts["ten"])
    # Do not award half-points for absent history or a wholly flat signal on a date.
    score = score.where(factors.notna() & score.groupby(level=0).transform("std").gt(0))
    hits = paired_hits(score, y, ranks)
    pair = hits.loc[
        (hits.index.get_level_values("i") == 2) & (hits.index.get_level_values("j") == 3)
    ]
    by_year = []
    for year in YEARS:
        row = {"year": year}
        for k in raw:
            record = row | {"factor": k}
            for name, x in [("head", hits), ("boundary", pair)]:
                z = x.loc[x.index.get_level_values(0).year == year, k]
                record[name + "_count"] = int(z.count())
                record[name + "_win"] = z.mean()
            by_year.append(record)
    yearly = pd.DataFrame(by_year)
    result = []
    for k in raw:
        c = corr.loc[k].abs()
        wins = int(yearly.loc[yearly.factor == k, "head_win"].gt(0.5).sum())
        rate = hits[k].mean()
        summary = {
            "factor": k,
            "pool": "B" if k.startswith("ext_") else "A",
            "coverage": factors[k].notna().mean(),
            "max_abs_corr": c.max(),
            "nearest": c.idxmax() if c.notna().any() else None,
            "head_win": rate,
            "head_pairs": hits[k].count(),
            "head_wins": wins,
            "boundary_win": pair[k].mean(),
            "boundary_pairs": pair[k].count(),
        }
        for h in HEADS:
            block = detail.loc[(detail["head"] == h) & (detail.factor == k)]
            for n in ["residual_rank_ic", "oriented_rank_ic"]:
                summary[h + "_" + n] = block[n].mean()
                summary[h + "_" + n + "_wins"] = int(block[n].gt(0).sum())
        fail = []
        if not (c.notna().all() and c.max() < 0.65):
            fail.append("CORR")
        if not rate > 0.50:
            fail.append("HEAD")
        if wins < 4:
            fail.append("YEARS")
        result.append(summary | {"gate": "+".join(fail) if fail else "PASS"})
    return {
        "screening": pd.DataFrame(result),
        "residual_ic": detail,
        "head_years": yearly,
        "feature_correlations": corr.rename_axis("factor").reset_index(),
    }
