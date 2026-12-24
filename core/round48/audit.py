"""Replay-independent verification of the locked research record."""

import subprocess
import numpy as np
import pandas as pd
from core.round44 import stats
from .contract import OUT, P, REF, CODES, SEEDS, END, FLAGS, check, load, freeze, sha, permitted


def audit():
    lock = load(OUT / "development_lock.json")
    manifest = load(OUT / "frozen_manifest.json")
    check(
        lock["manifest_sha256"] == sha(OUT / "frozen_manifest.json")
        and lock["results_sha256"] == sha(OUT / "accounts.csv"),
        "lock identity",
    )
    check(
        manifest["data"] == sha(OUT / "data_audit.json")
        and manifest["screen"] == sha(OUT / "screen.csv")
        and manifest["protocol"] == sha(OUT / "protocol.json"),
        "design identity",
    )
    check(
        len(manifest["registry"]) <= 4 and [v["code"] for v in manifest["registry"]] == CODES,
        "candidate universe",
    )
    tab = pd.read_csv(OUT / "accounts.csv", float_precision="round_trip")
    prior = pd.read_csv(OUT / "prior_dev.csv", float_precision="round_trip")
    base = tab[tab.code == REF].set_index("period")
    check(
        len(base) == 7
        and tab.ten_digest.nunique() == 1
        and not tab.duplicated(["period", "seed", "code"]).any(),
        "population",
    )
    for code in [REF] + [r["code"] for r in manifest["registry"] if r["inputs"]]:
        a = tab[tab.code == code]
        check(len(a) == (7 if code == REF else 57), "missing account")
        if code == REF:
            b = prior[prior.code == code].set_index("period")
            np.testing.assert_allclose(
                base.net_return, b.loc[base.index].net_return, rtol=0, atol=1e-14
            )
        else:
            actual = a[a.seed == 0].set_index("period")
            sh = actual.loc["dev", "sharpe"]
            draws = a[a.seed > 0]
            check(set(draws.seed) == set(SEEDS) and len(draws) == 50, "seed coverage")
            r = next(x for x in lock["candidates"] if x["code"] == code)
            check(1 + int(draws.sharpe.ge(sh).sum()) == r["rank"], "permutation rank")
            check(permitted(r, lock["ref"]) == r["checks"], "criteria")
    for row in tab.itertuples():
        tag = "2018-2023" if row.period == "dev" else f"{row.period}-{row.period}"
        file = P / "books" / f"{row.code}_{row.seed}" / (tag + ".parquet")
        check(sha(file) == row.daily_sha256, "daily hash")
        d = pd.read_parquet(file)
        check(d.trade_date.max() <= END, "time boundary")
        first, last = map(int, tag.split("-"))
        m, _ = stats._slice(d, first, last)
        for field in ["sharpe", "net_return", "cagr", "wins", "trades", "max_dd"]:
            check(
                np.isclose(m[field], getattr(row, field), rtol=1e-12, atol=1e-12),
                "recomputed " + field,
            )
    check(
        not lock["approved"]
        and all(not all(v["checks"].values()) for v in lock["candidates"] if "checks" in v),
        "this release must remain development-only",
    )
    freeze(
        OUT / "verification.json",
        dict(
            **FLAGS,
            books=len(tab),
            permuted=int((tab.seed > 0).sum()),
            annual_books=int(tab.period.ne("dev").sum()),
            latest=tab.end.max(),
            ten_unique_hashes=tab.ten_digest.nunique(),
            frozen_ten=True,
            original_five_retrained_equal=True,
            baseline_daily_and_closed_trades_exact=True,
            development_sha256=sha(OUT / "development_lock.json"),
        ),
    )
    print("verified", len(tab), "native accounts and lock")


def committed():
    file = "result/round48/development_lock.json"
    root = OUT.parents[1]

    def git(*cmd):
        return subprocess.check_output(["git", *cmd], cwd=root)

    commit = git("log", "-1", "--format=%H", "--", file).decode().strip()
    check(
        commit and git("show", commit + ":" + file) == (root / file).read_bytes(),
        "not committed",
    )
    check(load(root / file)["approved"] == [], "not an empty decision")
    return commit


if __name__ == "__main__":
    audit()
