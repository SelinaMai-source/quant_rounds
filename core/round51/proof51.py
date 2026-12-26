"""Audit the single frozen four-input result in the historical window only."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import pandas as pd
from common import group_metric
from study51 import V, D, FIRST, TIES, check, read, seal, sha, KEYS
from replaybase import archive_keys, archive_rank, verify_picks, ANCHOR
from additive51 import blend, P, Q
from validate51 import bars_for, install_lookup, ARCHIVE_END
from book51 import jobs_for

NAME = "price_cost_spread"
DIRECTORY = Q / "history" / NAME


def audit(job):
    import native as n

    c, g, i = job
    values = predictions[c][g]
    frame = events.assign(score=values)
    if g < 3:
        frame = frame.assign(tie=np.random.default_rng(TIES[i]).random(len(events)))
    chosen = (
        frame.sort_values(
            ["signal_date", "score", "tie" if g < 3 else "instrument_id"],
            ascending=[True, False, True],
        )
        .groupby("signal_date", sort=False)
        .head(3)
    )
    picks = chosen[["signal_date", "instrument_id", "score"]].sort_values(
        ["signal_date", "score", "instrument_id"],
        ascending=[True, False, True],
        ignore_index=True,
    )
    record = n.run(picks)
    nav = n.audit(record)
    if c == ANCHOR:
        root = V / "validated51/history" / ANCHOR
        with np.load(root / f"b{g}_{i}.npz") as st:
            expected = st["assets"]
        path = root / f"b{g}"
    else:
        expected = target[g * 30 + i]
        path = DIRECTORY / str(g)
    check(np.array_equal(nav, expected), "native history validation")
    if i == 0:
        for key in ["picks", "nav", "trades", "costs", "rejections"]:
            saved = pd.read_parquet(path / (key + ".parquet")).reset_index(drop=True)
            actual = (picks if key == "picks" else record[key]).reset_index(drop=True)
            pd.testing.assert_frame_equal(actual.isna(), saved.isna())
            pd.testing.assert_frame_equal(
                actual.astype(object).where(actual.notna(), None),
                saved.astype(object).where(saved.notna(), None),
                check_exact=True,
                check_dtype=False,
            )
    return nav


def joint_bootstrap(nav, calendar, seed=510227, draws=5000, block=20):
    # All paired accounts use the same circular 20-session blocks in each draw.
    r = np.diff(nav, axis=1) / nav[:, :-1]
    t = r.shape[1]
    groups = len(nav) // 2
    check(t > block and len(nav) == groups * 2, "paired shape")
    amounts = np.stack([r, r**2, np.log1p(r)], axis=2).transpose(1, 0, 2)
    z = np.concatenate([amounts, amounts[:block]], axis=0)
    z = np.concatenate([np.zeros_like(z[:1]), z.cumsum(0)], axis=0)
    blocks = z[block : block + t] - z[:t]
    gen = np.random.default_rng(seed)
    sims = []
    for batch in range(0, draws, 64):
        start = gen.integers(t, size=(min(64, draws - batch), (t + block - 1) // block))
        total = blocks[start[:, : t // block]].sum(1)
        if t % block:
            total += z[start[:, -1] + t % block] - z[start[:, -1]]
        m = total[:, :, 0] / t
        std = np.sqrt((total[:, :, 1] - m * m * t) / (t - 1))
        ratios = m * np.sqrt(252) / std
        growth = np.expm1(total[:, :, 2] * 365.25 / (calendar[-1] - calendar[0]).days)
        sims.append(
            np.stack(
                [
                    q[:, groups:].mean(1) - q[:, :groups].mean(1)
                    for q in (growth, ratios)
                ],
                axis=1,
            )
        )
    sims = np.vstack(sims)
    return {
        k: np.quantile(sims[:, j], [0.025, 0.975]).tolist()
        for j, k in enumerate(["annual", "sharpe"])
    }


def main():
    global predictions, events, target
    import native as n

    reg = read(P / "lock.json")
    check(reg["approved"] == [NAME], "selected candidate")
    for key, h in reg["files"].items():
        check(sha(P / key) == h, "evidence")
    keys = archive_keys()
    values = pd.read_parquet(
        V / "approved.parquet",
        columns=KEYS + [NAME],
        filters=[("trade_date", ">=", FIRST), ("trade_date", "<", ARCHIVE_END)],
    )
    check(values[KEYS].equals(keys), "approved values")
    baseline = archive_rank()
    verify_picks(keys, baseline)
    predictions = {
        ANCHOR: baseline,
        NAME: blend(baseline, values[NAME], keys.trade_date, -1),
    }
    target = np.vstack(
        [np.load(DIRECTORY / (name + ".npy")) for name in ["original", "ten"]]
    )
    events = keys.rename(columns={"trade_date": "signal_date"})
    n.V = D
    n.init()
    bars, cal = bars_for("history", n.fs)
    install_lookup(n, bars, cal)
    n.END = ARCHIVE_END
    n.days = list(cal)
    tasks = jobs_for(ANCHOR) + jobs_for(NAME)
    with ProcessPoolExecutor(26, mp_context=mp.get_context("fork")) as pool:
        nav = np.stack(list(pool.map(audit, tasks)))
    print("Identical native NAV paths", len(nav), flush=True)
    stats = group_metric(nav, cal)
    summary = []
    intervals = {}
    for style, idx in [("original", np.arange(90)), ("ten", np.array([90]))]:
        a = stats.iloc[idx].reset_index(drop=True)
        b = stats.iloc[idx + 91].reset_index(drop=True)
        deltas = b.astype(float) - a.astype(float)
        for k in deltas:
            aggregate = "sum" if k == "passed" else "mean"
            d = deltas[k]
            summary.append(
                dict(
                    mode=style,
                    metric=k,
                    parent=a[k].agg(aggregate),
                    child=b[k].agg(aggregate),
                    delta=d.agg(aggregate),
                    wins=int((d > 1e-12).sum()),
                    losses=int((d < -1e-12).sum()),
                    ties=int((d.abs() <= 1e-12).sum()),
                )
            )
        intervals[style] = joint_bootstrap(nav[np.r_[idx, idx + 91]], cal)
    m = pd.DataFrame(summary)
    m.to_csv(P / "matched.csv", index=False)
    amounts = pd.read_csv(P / "basket_changes.csv").query("scenario=='original'")
    record = dict(
        paths=len(nav),
        nav_identical=True,
        standard_schedule=True,
        detail_ledgers=8,
        sessions=len(cal),
        days_with_signals=len(cal) - 1,
        dates=[str(t.date()) for t in (cal[0], cal[-1])],
        annual_wins=int(
            (
                m.loc[(m["mode"] == "original") & m.metric.str.isdigit(), "delta"] > 0
            ).sum()
        ),
        mean_basket_change=amounts.basket_changes.mean(),
        mean_top1_change=amounts.first_changes.mean(),
        seed=510227,
        draws=5000,
        calendar_block=20,
        intervals=intervals,
        selection_adjusted=False,
        files={
            k: sha(P / k)
            for k in [
                "history.csv",
                "history_paths.csv",
                "basket_changes.csv",
                "matched.csv",
                "lock.json",
            ]
        },
    )
    seal(P / "verification.json", record)
    print(record)


if __name__ == "__main__":
    main()
