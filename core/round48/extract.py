"""One-way input projection. No full-file hashing of mixed-period sources."""

import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from .contract import (
    DATA,
    END,
    FIELDS,
    H,
    KEYS,
    OUT,
    ROOT,
    START,
    check,
    freeze,
    n,
    preregister,
    sha,
    load,
)
from .features import build
from core.round44.screen import readonly


def external(folder):
    check(
        not folder.is_symlink()
        and folder.is_dir()
        and not folder.stat().st_mode & 0o222
        and not folder.resolve().is_relative_to(ROOT),
        "unsealed or in-tree input",
    )
    manifest = folder / "manifest.json"
    readonly(manifest)
    info = load(manifest)
    check(
        info["train_end"] == "2021-12-31"
        and info["validation_end"] == "2023-12-31"
        and info["first"] == str(START.date())
        and info["last"] == str(END.date()),
        "export clock",
    )
    check(
        len(info["files"]) <= 10
        and (0 < info["transport_attempts"] <= 300)
        and info["candidate_attempts"] >= info["slots"] >= len(info["files"]),
        "export identity",
    )
    check(
        {p.name for p in folder.iterdir()}
        == {"manifest.json", *(i["file"] for i in info["files"])},
        "unexpected file",
    )
    data = {}
    for item in info["files"]:
        k = item["id"]
        check(
            re.fullmatch("[0-9a-f]{16}", k)
            and k not in data
            and item["file"] == k + ".parquet",
            "id",
        )
        f = folder / item["file"]
        readonly(f)
        pf = pq.ParquetFile(f)
        check(
            pf.schema_arrow.names == ["date", "instrument_id", "value"]
            and pf.metadata.num_rows == item["rows"],
            "schema",
        )
        for i in range(pf.num_row_groups):
            stats = pf.metadata.row_group(i).column(0).statistics
            check(
                stats
                and stats.has_min_max
                and not stats.null_count
                and START <= pd.Timestamp(stats.min) <= pd.Timestamp(stats.max) <= END,
                "row group clock",
            )
        check(sha(f) == item["sha256"], "factor hash")
        values = pd.read_parquet(
            f, filters=[("date", ">=", START), ("date", "<=", END)]
        ).rename(columns={"date": "trade_date"})
        check(
            len(values) == item["rows"]
            and values.value.count() == item["valid"]
            and not values[KEYS].isna().any().any()
            and values.trade_date.min() == START
            and values.trade_date.max() == END
            and values.trade_date.dt.normalize().equals(values.trade_date)
            and not np.isinf(values.value).any(),
            "factor keys",
        )
        data[k] = values.set_index(KEYS, verify_integrity=True).value.sort_index()
        check(data[k].index.equals(next(iter(data.values())).index), "key drift")
    return pd.DataFrame(data).add_prefix("ext_"), sha(manifest)


def read(file, day, fields, lo, hi, extra=()):
    check(lo <= hi <= END, "outside development")
    data = pd.read_parquet(
        file, columns=fields, filters=[(day, ">=", lo), (day, "<=", hi), *extra]
    )
    check(data[day].between(lo, hi).all() and len(data) > 0, "calendar")
    return data


def main(folder):
    preregister()
    DATA.mkdir(parents=True, exist_ok=True)
    check(not (OUT / "development_lock.json").exists(), "sealed")
    tables = {}

    def save(name, df, day):
        check(df[day].max() <= END, "cutoff")
        path = DATA / (name + ".parquet")
        df.to_parquet(path, index=False)
        tables[name] = dict(
            rows=len(df),
            first=str(df[day].min().date()),
            last=str(df[day].max().date()),
            sha256=sha(path),
        )

    src = n.SOURCE / "data"
    arch = ROOT.parents[1] / "result/round7" / n.CANDIDATE_CODE
    early = pd.Timestamp("1990-01-01")
    last = END - pd.Timedelta(days=1)
    target = [H.target, H.label_end_column]
    fields = KEYS + FIELDS
    train = read(
        src / "five_train.parquet",
        "trade_date",
        fields + target,
        pd.Timestamp("2015-01-01"),
        pd.Timestamp("2022-12-31"),
        [(target[-1], "<", pd.Timestamp("2023-01-01"))],
    )
    check((train[H.label_end_column] > train.trade_date).all(), "training maturity")
    test = (
        read(src / "five_candidates.parquet", "trade_date", fields, START, last)
        .dropna(subset=FIELDS)
        .sort_values(KEYS, ignore_index=True)
    )
    labels = read(
        src / "five_candidates.parquet",
        "trade_date",
        KEYS + target,
        START,
        last,
        [(target[-1], "<=", END)],
    )
    check((labels[target[-1]] > labels.trade_date).all(), "label clock")
    for k, z in [("train", train), ("forecast", test), ("labels", labels)]:
        check(not z.duplicated(KEYS).any(), "duplicates")
        save(k, z, "trade_date")
    for h in ["five", "ten"]:
        base = read(
            n.SOURCE / f"private/scopes/{h}_base.parquet", "signal_date", n.PRED, START, last
        )
        save(h, base, "signal_date")
        if h == "five":
            n._same(
                test[KEYS],
                base.rename(columns={"signal_date": "trade_date"})[KEYS].sort_values(KEYS),
            )
    risk = read(src / "risk_panel.parquet", "signal_date", None, early, last)
    quotes = read(
        src / "opening_quotes.parquet",
        "trade_date",
        KEYS + ["known_gap", "open_reason", "entry_date"],
        early,
        last,
        [("entry_date", "<=", END)],
    )
    check((quotes.entry_date > quotes.trade_date).all(), "quote maturity")
    q = quotes.drop(columns="entry_date").rename(
        columns={
            "trade_date": "signal_date",
            "known_gap": "d1_open_gap",
            "open_reason": "label_reject_reason",
        }
    )
    n._same(q.sort_values(n.SIG), risk.sort_values(n.SIG))
    save("risk", risk, "signal_date")
    save(
        "context",
        read(
            src / "context.parquet",
            "trade_date",
            ["trade_date", "market_up_ratio", "market_limit_count"],
            early,
            END,
        ),
        "trade_date",
    )
    for name in ["pre_risk_fused", "daily_risk", "signals"]:
        save(
            "old_" + name,
            read(
                n.SOURCE / f"private/strategies/{n.PRIOR}/{name}.parquet",
                "signal_date",
                None,
                START,
                last,
            ),
            "signal_date",
        )
    save(
        "reference_nav",
        read(arch / "nav.parquet", "trade_date", ["trade_date", "total_asset"], START, END),
        "trade_date",
    )
    save(
        "reference_trades",
        read(arch / "trades.parquet", "actual_exit_date", None, START, END),
        "actual_exit_date",
    )
    save(
        "market",
        read(src / "market.parquet", "trade_date", None, pd.Timestamp("2017-12-02"), END),
        "trade_date",
    )
    ids = (
        pd.concat([train[KEYS], test[KEYS]], ignore_index=True)
        .drop_duplicates()
        .sort_values(KEYS, ignore_index=True)
    )
    ext, receipt = external(folder)
    values = build(ids)
    if not ext.empty:
        values = values.join(ext, how="left", validate="one_to_one")
    save("values", values.reset_index(), "trade_date")
    freeze(
        OUT / "data_audit.json",
        dict(
            tables=tables,
            manifest_sha256=receipt,
            external_ids=list(ext),
            protocol_sha256=sha(OUT / "protocol.json"),
        ),
    )
    print(tables["values"], tables["forecast"], list(ext))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--external-factor-dir", type=Path, required=True)
    main(p.parse_args().external_factor_dir)
