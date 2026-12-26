"""One matched, descriptive replay on the old eight-year benchmark only."""

import argparse
import subprocess
import numpy as np
import pandas as pd
import additive51 as add
from additive51 import P, CONTROL
from study51 import OUT, V, D, ROOT, KEYS, FIRST, END, TIES, check, read, sha, seal
from book51 import jobs_for

BATCHES = ["original", "pressure", "distribution"]
LOCK = P / "lock.json"


def selection():
    check(not LOCK.exists(), "already locked")
    ranking = []
    files = {}
    seen = set()
    dev = pd.read_csv(V / CONTROL / "paths.csv", float_precision="round_trip")
    early = []
    for b in BATCHES:
        for suffix in [
            "policy.json",
            "summary.csv",
            "ten.csv",
            "paths.csv",
            "correlation.csv",
        ]:
            fn = b + "_" + suffix
            files[fn] = sha(P / fn)
        policy = read(P / (b + "_policy.json"))
        s = pd.read_csv(P / (b + "_paths.csv"), float_precision="round_trip")
        corr = pd.read_csv(P / (b + "_correlation.csv"))
        names = {
            k: (z, sign)
            for z, fields in policy["features"].items()
            for k, sign in fields.items()
        }
        check(set(corr.left) == set(names) and not (set(names) & seen), "universe")
        seen.update(names)
        for k, col in corr.groupby("left"):
            qualified = len(col) == 3 and (col.mean_spearman.abs() < 0.45).all()
            check(col.eligible.eq(qualified).all(), "gate")
            if not qualified:
                continue
            x = s[s.code == k]
            a = add.assess(x, dev)
            check(
                set(a.scenario)
                == (
                    {"ten", "original"}
                    if a.loc[a.scenario == "ten", "passed_gate"].item()
                    else {"ten"}
                ),
                "ten veto",
            )
            clock = policy["features"][names[k][0]]
            check(clock[k] in [-1, 1], "direction")
            if len(a) == 1:
                early.append(k)
                continue
            ranking.append(
                dict(
                    code=k,
                    source=names[k][0],
                    direction=names[k][1],
                    eligible=bool(a.passed_gate.all()),
                    **{
                        "min_delta_" + t: float(a["delta_" + t].min())
                        for t in ["annual", "sharpe", "dd", "ex3", "passed"]
                    },
                )
            )
    r = sorted(
        ranking,
        key=lambda j: (
            not j["eligible"],
            -j["min_delta_ex3"],
            -j["min_delta_sharpe"],
            -j["min_delta_annual"],
            j["code"],
        ),
    )
    selected = [v["code"] for v in r if v["eligible"]][:3]
    seal(
        LOCK,
        dict(
            ranking=r,
            approved=selected,
            screened=sorted(early),
            files=files,
            count=len(seen),
            tested=len(r) + len(early),
            history_end="2025-12-31",
            reference=CONTROL,
            decision="Descriptive historical comparison only. No 2026 or subsequent signal or return.",
            pass_criterion="Beat the original mean annual return, Sharpe and ex3 without a larger absolute drawdown, preserving 90 passes. Also disclose ex1 and ex2.",
        ),
    )
    print(selected)


def joined(name, src, keys):
    pre = keys[keys.trade_date < END]
    extra = keys[keys.trade_date >= END].reset_index(drop=True)
    path = V / (src + ".parquet")
    check(
        sha(path) == read(OUT / (src + "_receipt.json"))["sha256"], "development input"
    )
    old = pd.read_parquet(
        path,
        columns=KEYS + [name],
        filters=[("trade_date", ">=", FIRST), ("trade_date", "<", END)],
    )
    check(old[KEYS].equals(pre[KEYS]), "closed development")
    cap = pd.Timestamp("2025-12-30")
    check(keys.trade_date.max() == cap, "calendar limit")
    if name == "price_cost_spread":
        new = pd.read_parquet(
            V / "approved.parquet",
            columns=KEYS + [name],
            filters=[("trade_date", ">=", END), ("trade_date", "<=", cap)],
        )
    elif src == "distribution":
        from distribution51 import generate

        new = generate(extra, cap)[KEYS + [name]]
    elif src == "pressure":
        from pressure51 import generate

        new = generate(extra, cap)[KEYS + [name]]
    else:
        raise ValueError("no replay adapter")
    data = pd.concat([old, new], ignore_index=True)
    check(data[KEYS].equals(keys), "exact event clock")
    return data[name]


def history():
    from replaybase import archive_rank, archive_keys, verify_picks
    from validate51 import init_window

    rec = read(LOCK)
    for f, h in rec["files"].items():
        check(sha(P / f) == h, "trial identity")
    rel = str(LOCK.relative_to(ROOT))
    checked = subprocess.check_output(["git", "show", "HEAD:" + rel], cwd=ROOT)
    check(
        checked == LOCK.read_bytes() and not (P / "history.csv").exists(), "frozen once"
    )
    keys, s = archive_keys(), archive_rank()
    print("anchor reproduction", verify_picks(keys, s), flush=True)
    add.window = "history"
    add.scores = {}
    for a in rec["ranking"]:
        name = a["code"]
        if name not in rec["approved"]:
            continue
        z = joined(name, a["source"], keys)
        add.scores[name] = add.blend(s, z, keys.trade_date, a["direction"])
    check(0 < len(add.scores) <= 3, "single release")
    import native as n

    n.V = D
    n.init()
    original = n.fs.run_fixed_dual_sleeve_top3_backtest
    n.fast()
    dates = init_window(
        "history",
        n,
        keys,
        add.scores,
        original,
        n.fs.run_fixed_dual_sleeve_top3_backtest,
    )
    check(
        len(dates) == 1942 and dates[-1] == pd.Timestamp("2025-12-31"), "history only"
    )
    n.END = dates[-1]
    add.ties = [n.tie(i) for i in TIES]
    parent = pd.read_csv(OUT / "holdout_accounts.csv", float_precision="round_trip")
    parent = parent[(parent.window == "history") & (parent.code == CONTROL)]
    check(len(parent) == 91, "parent")
    tasks = [job for k in add.scores for job in jobs_for(k)]
    df = add.run_accounts(tasks, 30)
    summary = add.assess(df, parent)
    for k in ["2026", "2026.0"]:
        check(k not in df, "period")
    changes = []
    for code, values in add.scores.items():
        for g in range(4):
            for tie in range(1 if g == 3 else 30):
                nonce = n.ids if g == 3 else add.ties[tie]
                a = n.picks(s[g], nonce)
                b = n.picks(values[g], nonce)
                altered = (np.sort(a, axis=1) != np.sort(b, axis=1)).any(1)
                changes.append(
                    dict(
                        code=code,
                        scenario="ten" if g == 3 else "original",
                        batch=g % 3,
                        tie=tie,
                        days=len(a),
                        basket_changes=int(altered.sum()),
                        first_changes=int((a[:, 0] != b[:, 0]).sum()),
                    )
                )
    pd.DataFrame(changes).to_csv(P / "basket_changes.csv", index=False)
    df.to_csv(P / "history_paths.csv", index=False)
    summary.to_csv(P / "history.csv", index=False)
    check(summary[summary.scenario == "original"].paths.eq(90).all(), "path count")
    print(
        summary[
            [
                "code",
                "scenario",
                "annual",
                "dd",
                "sharpe",
                "ex1",
                "ex2",
                "ex3",
                "passed",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["lock", "history"])
    args = p.parse_args()
    (selection if args.action == "lock" else history)()
