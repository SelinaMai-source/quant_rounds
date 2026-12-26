"""Project already audited exchange and seat summaries onto the development key set."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from study51 import ALT, OUT, V, LOCK, FIRST, KEYS, END, base, read, check, sha, seal


def align(events, data, verified):
    check(
        not data.duplicated(KEYS).any() and data.trade_date.max() <= END,
        "event identity",
    )
    merged = events[KEYS].merge(data, on=KEYS, how="left", validate="1:1")
    check(merged[KEYS].equals(events[KEYS]), "universe changed")
    names = [
        c
        for c in ALT
        if c in merged and merged.loc[merged.trade_date >= FIRST, c].notna().any()
    ]
    check(
        all(isinstance(verified.get(k), bool) for k in names),
        "missing availability decision",
    )
    check(
        not np.isinf(merged[names].to_numpy(dtype=float, na_value=np.nan)).any(),
        "invalid value",
    )
    return merged[KEYS + names], names


def project(directory):
    check(not LOCK.exists(), "closed")
    path = directory / "alt51.parquet"
    audit = directory / "alt51_audit.json"
    info = read(audit)
    check(info["sha256"] == sha(path), "alternative checksum")
    check(
        info["base_sha256"]
        == read(OUT / "protocol.json")["raw_development"]["base.parquet"],
        "alternative universe",
    )
    values = pd.read_parquet(path, filters=[("trade_date", "<=", END)])
    panel, names = align(base(), values, info["verified"])
    dest = V / "alternative.parquet"
    panel.to_parquet(dest, index=False)
    seal(OUT / "alt51_audit.json", info)
    seal(
        OUT / "alternative_receipt.json",
        dict(
            sha256=sha(dest),
            fields=names,
            source_sha256=sha(path),
            verified={c: info["verified"][c] for c in names},
            unavailable=[c for c in ALT if c not in names],
            counts=panel[panel.trade_date >= FIRST][names].count().to_dict(),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", type=Path, required=True)
    project(p.parse_args().input_dir)
