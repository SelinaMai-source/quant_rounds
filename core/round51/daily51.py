"""Rebuild the four daily summaries on the current event set. No outcomes are read."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from study51 import (
    V,
    OUT,
    DAILY,
    RECENT,
    FIRST,
    END,
    P50,
    ROOT,
    KEYS,
    base,
    sha,
    seal,
    read,
    check,
    parquet,
)

DAY, ID = KEYS


def block(path, table, year, cols):
    check(2014 <= year <= 2023, "year")
    files = sorted((path / table / f"year={year}").rglob("*.parquet"))
    x = pq.read_table(
        files,
        columns=KEYS + cols,
        partitioning=None,
        filters=[(DAY, "<=", END.date())],
        use_threads=False,
    ).to_pandas(date_as_object=False)
    x[DAY] = x[DAY].astype("datetime64[ns]")
    check(
        x[DAY].dt.year.eq(year).all()
        and x[DAY].le(END).all()
        and not x.duplicated(KEYS).any(),
        table,
    )
    return x


def history(raw, events):
    price = raw.sort_values([ID, DAY], ignore_index=True)
    ids = price[ID].to_numpy()
    loc = pd.MultiIndex.from_frame(price[KEYS]).get_indexer(
        pd.MultiIndex.from_frame(events[KEYS])
    )
    # Exclude the triggering day's bar. A missing price event must never alias another stock.
    ix = loc[:, None] - np.arange(1, 61)
    ok = (ix >= 0) & (ids[np.maximum(ix, 0)] == events[ID].to_numpy()[:, None])

    def lag(name):
        return np.where(
            ok,
            price[name].to_numpy(dtype=float, na_value=np.nan)[np.maximum(ix, 0)],
            np.nan,
        )

    r = lag("close") / lag("pre_close") - 1
    amt = lag("amount")[:, :20]
    t = lag("turnover_rate")[:, :20]
    s = t.sum(1)
    out = events.copy()
    out[DAILY[0]] = np.square(np.minimum(r, 0)).mean(1)
    out[DAILY[1]] = np.divide(
        (t * t).sum(1), s * s, out=np.full_like(s, np.nan), where=s > 0
    )
    out[DAILY[2]] = t[:, :5].mean(1)
    out[DAILY[3]] = np.mean(np.abs(r[:, :20]) / np.where(amt > 0, amt, np.nan), axis=1)
    return out


def build(root, reference):
    x = base()[KEYS]
    prev = []
    frames = []
    for y in range(2014, 2024):
        bars = block(
            root, "daily_raw", y, ["close", "pre_close", "amount", "volume", "paused"]
        )
        bars = bars[
            (~bars.paused.fillna(True))
            & (bars.volume > 0)
            & (bars.close > 0)
            & (bars.pre_close > 0)
        ]
        val = block(root, "daily_valuation", y, ["turnover_rate", "available_at"])
        available = pd.to_datetime(val.available_at).dt.normalize().le(val[DAY])
        val = val[available & (val.turnover_rate >= 0)]
        z = bars.merge(
            val[KEYS + ["turnover_rate"]], on=KEYS, how="left", validate="1:1"
        )
        prev.append(z)
        if y > 2014:
            frames.append(
                history(pd.concat(prev, ignore_index=True), x.loc[x[DAY].dt.year == y])
            )
            print(y, frames[-1][DAILY].count().tolist(), flush=True)
        # Long suspensions can bridge calendar years. Retain the latest sixty valid
        # observations per security even if the preceding year contained no bars.
        prev = [
            pd.concat(prev, ignore_index=True)
            .sort_values([ID, DAY])
            .groupby(ID, sort=False)
            .tail(60)
        ]
    panel = pd.concat(frames, ignore_index=True)
    check(panel[KEYS].equals(x), "key order")
    archived = parquet(
        reference, KEYS + ["down_p60", "hhi_pre", "turn_p5", "impact_p20"], FIRST
    ).rename(columns={"hhi_pre": "hhi_pre20"})
    overlap = panel.merge(archived, on=KEYS, validate="1:1", suffixes=("", "_archive"))
    check(len(overlap) > 20000, "insufficient overlap")
    report = {}
    for k in DAILY:
        a, b = overlap[k], overlap[k + "_archive"]
        report[k] = dict(
            total=len(a),
            observed=int((a.notna() & b.notna()).sum()),
            unequal=int(
                (~np.isclose(a, b, atol=1e-12, rtol=1e-8, equal_nan=True)).sum()
            ),
            max_abs=float(abs(a - b).max()),
        )
    old = P50 / "simple_daily.parquet"
    check(
        sha(old) == read(ROOT / "result/round50/simple_daily_audit.json")["sha256"],
        "recent source",
    )
    src = parquet(old, KEYS + RECENT)
    check(src[KEYS].equals(panel[KEYS]), "recent header")
    panel = panel.join(src[RECENT])
    path = V / "domestic.parquet"
    panel.to_parquet(path, index=False)
    seal(
        OUT / "domestic_receipt.json",
        dict(
            fields=DAILY + RECENT,
            sha256=sha(path),
            recent_sha256=sha(old),
            overlap=report,
            availability="Turnover series follow archived available_at date, not proof of first-release vintage.",
        ),
    )
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    build(args.snapshot, args.reference)
