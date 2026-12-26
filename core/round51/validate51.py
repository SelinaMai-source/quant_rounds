"""One-shot locked continuation and a matched archived-window replication.

Run strictly after committing the selection by itself. The CLI is a separate
process to isolate the native fee adapter. Completed sessions cannot be reopened.
"""

import argparse
import fcntl
import functools
import hashlib
import json
import multiprocessing as mp
import subprocess
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from common import PORT, group_metric
from study51 import (
    BASES,
    CORE,
    D,
    END,
    FIRST,
    KEYS,
    LOCK,
    MODELS,
    OUT,
    PRIOR,
    ROOT,
    SEEDS,
    TIES,
    TOP,
    V,
    base,
    check,
    ensemble,
    read,
    sha,
)

ARCHIVE_END = pd.Timestamp("2025-12-31")
STOP = pd.Timestamp("2026-07-24")
CUTOFF = pd.Timestamp("2024-01-01")
ANCHOR = "A_BASE_P1"
WINDOWS = {"history": (FIRST, ARCHIVE_END), "extension": (CUTOFF, STOP)}
WORK = V / "validated51"
PANEL = V / "approved.parquet"
PERMIT = V / "validation51.json"
CLOSE = OUT / "validation_seal.json"
OLD_MARKET = PORT / "market.parquet"
NEW_MARKET = TOP / "result/round35_r7_v1/data/market.parquet"
REFERENCE = dict(
    annual=0.3862689424171735,
    dd=-0.3040607355889519,
    ex1=0.3123304490475259,
    ex2=0.2475059791445820,
    ex3=0.1923682199225780,
    sharpe=1.2303837673895968,
    passed=90,
)
LABEL = "label_exit_rule_net"
EXIT = "actual_exit_date"


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".writing")
    tmp.write_text(data)
    tmp.replace(path)


def put_json(path, data):
    put(
        path,
        json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
        + "\n",
    )


def atomic_array(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".writing")
    with tmp.open("wb") as f:
        np.savez(f, **data)
    tmp.replace(path)


def parent(code):
    return code[0] + "_BASE_" + code[-2:]


def select(lock, permit):
    approved = lock["approved"]
    check(
        approved == permit["approved"]
        and 1 <= len(set(approved)) == len(approved) <= 3,
        "empty, duplicate or unapproved selection",
    )
    check(
        lock["validation"]["window"] == ["2024-01-01", "2026-07-24"], "window changed"
    )
    expected = [
        r["code"]
        for r in lock["ranking"]
        if r["approved"] and r["eligible"] and r["clock"]
    ]
    check(approved == expected, "admission records")
    for code in approved:
        check(
            code[0] in BASES and code[-2:] in MODELS and code[2:-3] != "BASE",
            "candidate must have a paired parent",
        )
    return list(
        dict.fromkeys([ANCHOR] + [name for c in approved for name in (parent(c), c)])
    )


def commit_id():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    path = LOCK.relative_to(ROOT).as_posix()
    rev = git("log", "-1", "--format=%H", "--", path).decode().strip()
    check(bool(rev), "commit development lock first")
    check(git("show", rev + ":" + path) == LOCK.read_bytes(), "selection changed")
    names = (
        git("diff-tree", "--no-commit-id", "--name-only", "-r", rev)
        .decode()
        .splitlines()
    )
    check(names == [path], "lock must be committed separately")
    return rev


def authorization():
    check(not CLOSE.exists(), "already completed")
    frozen = read(LOCK)
    permit = read(PERMIT)
    check(sha(LOCK) == permit["lock_sha256"], "wrong selection")
    codes = select(frozen, permit)
    commit = commit_id()
    designs = {}
    ranks = {}
    for name, h in frozen["artifacts"].items():
        check(sha(OUT / name) == h, "development evidence " + name)
        if name.endswith("_design.json"):
            designs.update(read(OUT / name))
        if name.endswith("_models.json"):
            ranks.update(read(OUT / name))
    for code in codes:
        cols = BASES[code[0]] + ([] if code == parent(code) else [code[2:-3]])
        check(designs[code] == [code[-2:], cols], "frozen features")
        check(sha(V / code / "rank.npy") == ranks[code], "frozen ranks")
    check(sha(PANEL) == permit["sha256"], "approved panel hash")
    identity = dict(
        development_commit=commit,
        selection=sha(LOCK),
        panel=sha(PANEL),
        approved=frozen["approved"],
        codes=codes,
        factors={k: designs[k][1] for k in codes},
        ranking={k: ranks[k] for k in codes},
        permit=sha(PERMIT),
        stock_2018_25=sha(OLD_MARKET),
        stock_extension=sha(NEW_MARKET),
    )
    return identity


def resume_guard(start, resume, identity):
    if start.exists():
        check(resume and read(start) == identity, "different run or missing --resume")
    else:
        check(not resume, "no prior session")
        put_json(start, identity)


def load_panel(identity):
    cols = list(dict.fromkeys(KEYS + CORE + [c[2:-3] for c in identity["approved"]]))
    x = pd.read_parquet(PANEL, columns=cols, filters=[("trade_date", "<=", STOP)])
    y = pd.read_parquet(
        PANEL,
        columns=KEYS + [EXIT, LABEL],
        filters=[
            ("trade_date", "<", pd.Timestamp("2026-01-01")),
            (EXIT, "<", pd.Timestamp("2026-01-01")),
        ],
    )
    for frame in (x, y):
        frame["trade_date"] = pd.to_datetime(frame["trade_date"]).astype(
            "datetime64[ns]"
        )
        check(
            not frame.duplicated(KEYS).any() and not frame[KEYS].isna().any().any(),
            "panel keys",
        )
    y[EXIT] = pd.to_datetime(y[EXIT])
    check(
        (y.loc[y[LABEL].notna(), EXIT] > y.loc[y[LABEL].notna(), "trade_date"]).all(),
        "invalid label maturity",
    )
    x = x.merge(y, how="left", on=KEYS, validate="1:1").sort_values(
        KEYS, ignore_index=True
    )
    check(
        x.trade_date.max() <= STOP and x.trade_date.max() >= pd.Timestamp("2026-07-23"),
        "extension coverage",
    )
    old = base()
    dev = x[x.trade_date < END].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        dev[KEYS + CORE], old[KEYS + CORE], check_exact=True, check_dtype=False
    )
    check((dev.trade_date >= FIRST).sum() == 49946, "development keys")
    return x


def split(x, year):
    # Exit on the first session of a new year is not a mature training label.
    train = x[
        x.trade_date.dt.year.between(year - 3, year - 1)
        & (x[EXIT] < pd.Timestamp(year, 1, 1))
        & x[LABEL].notna()
    ]
    train = train[
        train.groupby("trade_date").instrument_id.transform("size") >= 2
    ].reset_index(drop=True)
    test = x[x.trade_date.dt.year == year].reset_index(drop=True)
    check(
        not train.empty
        and not test.empty
        and train[EXIT].max() < pd.Timestamp(year, 1, 1),
        "fold",
    )
    return train, test


def make_folds(x, identity):
    from first_board_hermes.baseline import daily_relevance

    columns = list(dict.fromkeys(c for v in identity["factors"].values() for c in v))
    history = 2023 if x.trade_date.eq(END).any() else 2024
    folds = {}
    audit = []
    for year in range(history, 2027):
        tr, te = split(x, year)
        target = daily_relevance(tr, target=LABEL, n_bins=10).to_numpy("i")
        folds[year] = (
            tr[columns],
            te[columns],
            target,
            tr.trade_date.factorize(sort=True)[0],
            te.trade_date.to_numpy(),
        )
        audit.append(
            dict(
                year=year,
                train=len(tr),
                predict=len(te),
                last_exit=str(tr[EXIT].max().date()),
                purpose="close_2023_boundary" if year == 2023 else "extension",
            )
        )
    return folds, audit


def batch_file(code, year, offset):
    return WORK / code / f"r_{year}_{offset}.npz"


def fit_batch(job):
    import xgboost as xgb

    code, year, offset = job
    path = batch_file(*job)
    tr, te, target, q, dates = FOLDS[year]
    cols = FEATURES[code]
    if len(cols) == 4 and tr[cols[-1]].nunique() < 2:
        cols = cols[:-1]
    train = tr[cols].to_numpy("f")
    pred = te[cols].to_numpy("f")
    check(np.isfinite(train).any(axis=0).all(), "empty training dimension")
    values = []
    for seed in SEEDS[offset : offset + 10]:
        model = xgb.XGBRanker(**(MODELS[code[-2:]] | {"random_state": seed}))
        model.fit(train, target, qid=q, verbose=False)
        values.append(
            pd.Series(model.predict(pred)).groupby(dates).rank(pct=True).to_numpy()
        )
    z = np.stack(values)
    check(np.isfinite(z).all(), "nonfinite ranks")
    atomic_array(path, scores=z)
    return code


def combine(z, dates):
    check(
        z.shape == (150, len(dates))
        and np.isfinite(z).all()
        and ((z > 0) & (z <= 1)).all(),
        "corrupt seed ranks",
    )
    return np.vstack((z.reshape(3, 50, -1).mean(axis=1), ensemble(z[:10], dates)))


def predict(x, identity, workers):
    global FOLDS, FEATURES
    import xgboost as xgb

    check(xgb.__version__ == read(PRIOR / "protocol.json")["xgb"], "version")
    FEATURES = identity["factors"]
    FOLDS, audit = make_folds(x, identity)
    jobs = [
        (c, y, i)
        for c in FEATURES
        for y in FOLDS
        for i in range(0, 150, 10)
        if not batch_file(c, y, i).exists()
    ]
    print("Extension batches", len(jobs), flush=True)
    if jobs:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
            for _ in pool.map(fit_batch, jobs):
                pass
    scores = {}
    dates = x.loc[x.trade_date >= FIRST, "trade_date"].to_numpy()
    audit_ranks = {}
    for code in FEATURES:
        dev = np.load(V / code / "rank.npy")
        check(dev.shape == (4, 49946), "frozen rank dimensions")
        pieces = [dev]
        for year, (_, _, _, _, t) in FOLDS.items():
            batches = []
            for offset in range(0, 150, 10):
                with np.load(batch_file(code, year, offset)) as saved:
                    batches.append(saved["scores"])
            z = combine(np.concatenate(batches), t)
            if year == 2023:
                old = dates[:49946] >= np.datetime64("2023-01-01")
                check(
                    np.array_equal(z[:, t < END.to_datetime64()], dev[:, old]),
                    "2023 rank overlap " + code,
                )
                z = z[:, t == END.to_datetime64()]
                check(z.shape[1] > 0, "missing boundary date")
            pieces.append(z)
        scores[code] = np.concatenate(pieces, axis=1)
        check(scores[code].shape == (4, len(dates)), "extension rank size")
        audit_ranks[code] = hashlib.sha256(scores[code].tobytes()).hexdigest()
    del FOLDS
    put_json(WORK / "predictions.json", dict(rank_sha256=audit_ranks, folds=audit))
    return scores


def bars_for(name, fs):
    begin, end = WINDOWS[name]
    # Preserve the archived prices, classification and execution marks to 2025.
    bars = pd.read_parquet(
        OLD_MARKET,
        filters=[("trade_date", ">=", begin), ("trade_date", "<=", ARCHIVE_END)],
    )
    if name == "extension":
        extra = pd.read_parquet(
            NEW_MARKET,
            filters=[("trade_date", ">", ARCHIVE_END), ("trade_date", "<=", end)],
        )
        check(not extra.empty, "2026 market unavailable")
        bars = fs._prepare_market(pd.concat([bars, extra], ignore_index=True))
    bars = bars.sort_values(KEYS, ignore_index=True)
    dates = pd.DatetimeIndex(bars.trade_date.unique())
    check(
        not bars.duplicated(KEYS).any() and dates[0] >= begin and dates[-1] == end,
        "market horizon",
    )
    if name == "history":
        check(len(dates) == 1942 and dates[0] == FIRST, "archived trading days")
    else:
        check(
            dates[0] == pd.Timestamp("2024-01-02") and dates.year.max() == 2026,
            "extension start",
        )
    return bars, dates


def install_lookup(n, bars, dates):
    # A fresh row cache per window. The fee, budget, lot and exit functions stay unchanged.
    lookup = pd.Index(bars.instrument_id.unique())
    cols = {c: i for i, c in enumerate(lookup)}
    rows = dict(zip(dates, range(len(dates))))
    matrix = np.full((len(rows), len(cols)), -1, dtype=np.int32)
    matrix[
        dates.get_indexer(bars.trade_date), lookup.get_indexer(bars.instrument_id)
    ] = np.arange(len(bars))
    vectors = {c: bars[c].to_numpy() for c in bars if c not in KEYS}

    @functools.lru_cache(40000)
    def row(_, day, code):
        if code not in cols:
            return None
        pos = matrix[rows[day], cols[code]]
        return {k: v[pos] for k, v in vectors.items()} if pos >= 0 else None

    n.fs._market_row = row
    n.market = n.fs.PreparedFixedSleeveMarket(
        bars, dates, None, n.fs._market_up_ratio(bars), {}, 5
    )


def init_window(name, n, panel, scores, original, fast):
    global CURRENT, STREAMS, WINDOW_SCORES, REGULAR
    bars, dates = bars_for(name, n.fs)
    install_lookup(n, bars, dates)
    events = panel[panel.trade_date >= FIRST][KEYS].reset_index(drop=True)
    use = (events.trade_date >= dates[0]) & (events.trade_date < dates[-1])
    n.P = (
        events[use].rename(columns={"trade_date": "signal_date"}).reset_index(drop=True)
    )
    if name == "history":
        check(len(n.P) == 72770, "archived universe")
    n.days = list(dates)
    n.ids = n.P.instrument_id.to_numpy()
    n.daycodes = dates.get_indexer(n.P.signal_date)
    check((n.daycodes >= 0).all(), "signal outside trading calendar")
    n.starts = np.r_[0, np.where(np.diff(n.daycodes))[0] + 1]
    REGULAR = (
        np.array_equal(n.daycodes[n.starts], np.arange(len(dates) - 1))
        and np.diff(np.r_[n.starts, len(n.P)]).min() >= 3
    )
    n.fs.run_fixed_dual_sleeve_top3_backtest = fast if REGULAR else original
    STREAMS = [n.tie(seed) for seed in TIES]
    WINDOW_SCORES = {c: s[:, use.to_numpy()] for c, s in scores.items()}
    CURRENT = name
    return dates


def path_file(job):
    code, batch, tie = job
    return WORK / CURRENT / code / f"b{batch}_{tie}.npz"


def account(job):
    import native as n

    code, batch, tie = job
    path = path_file(job)
    s = WINDOW_SCORES[code][batch]
    random = n.ids if batch == 3 else STREAMS[tie]
    if REGULAR:
        frame = n.pred(n.picks(s, random), s)
    else:
        # Unbalanced signal days must not borrow positions from another day.
        frame = (
            n.P.assign(score=s, tie=random)
            .sort_values(["signal_date", "score", "tie"], ascending=[True, False, True])
            .groupby("signal_date")
            .head(3)
            .drop(columns="tie")
        )
        frame = frame.sort_values(
            ["signal_date", "score", "instrument_id"], ascending=[True, False, True]
        )
    res = n.ex.run_local_fixed_sleeve_backtest(
        frame,
        n.market,
        config=n.cfg,
        start_date=str(n.days[0].date()),
        end_date=str(n.days[-1].date()),
        validation_hooks={"buy_extra_slippage_bps": 0},
    )
    assets = n.audit(res)
    check(
        np.array_equal(
            res["nav"].trade_date.to_numpy(), np.asarray(n.days, dtype="datetime64[ns]")
        ),
        "NAV calendar",
    )
    if tie == 0:
        folder = path.parent / f"b{batch}"
        folder.mkdir(exist_ok=True, parents=True)
        for key in ["nav", "trades", "costs", "rejections"]:
            res[key].to_parquet(folder / (key + ".parquet"), index=False)
        frame.to_parquet(folder / "picks.parquet", index=False)
    atomic_array(
        path,
        assets=assets,
        trades=len(res["trades"]),
        rejections=len(res["rejections"]),
    )
    return code


def collect(code, dates):
    from book51 import jobs_for, scenario

    rows = []
    nav = []
    for job in jobs_for(code):
        _, g, i = job
        with np.load(path_file(job)) as v:
            nav.append(v["assets"])
            rows.append(
                dict(
                    code=code,
                    window=CURRENT,
                    scenario=scenario(g),
                    batch=g % 3,
                    tie=TIES[i] if g != 3 else -1,
                    trades=int(v["trades"]),
                    rejections=int(v["rejections"]),
                )
            )
    assets = np.stack(nav)
    check(
        assets.shape == (91, len(dates)) and (assets[:, 0] == 300000).all(),
        "account count",
    )
    combined = pd.concat([pd.DataFrame(rows), group_metric(assets, dates)], axis=1)
    return combined


def anchor_audit(ledger):
    a = ledger[
        (ledger.code == ANCHOR)
        & (ledger.window == "history")
        & (ledger.scenario == "original")
    ]
    check(len(a) == 90, "archived accounts")
    rows = []
    for k, expected in REFERENCE.items():
        actual = float(a[k].sum() if k == "passed" else a[k].mean())
        rows.append(
            dict(
                metric=k,
                reference=expected,
                observed=actual,
                difference=actual - expected,
                matched=bool(abs(actual - expected) < 1e-10),
            )
        )
    report = pd.DataFrame(rows)
    check(report.matched.all(), "archived anchor mismatch")
    return report


def ledgers(panel, scores, workers):
    import native as n
    from book51 import jobs_for

    n.V = D
    n.init()
    original = n.fs.run_fixed_dual_sleeve_top3_backtest
    n.fast()
    fast = n.fs.run_fixed_dual_sleeve_top3_backtest
    parts = []
    windows = {}
    for name in WINDOWS:
        dates = init_window(name, n, panel, scores, original, fast)
        windows[name] = dict(
            first=str(dates[0].date()),
            last=str(dates[-1].date()),
            sessions=len(dates),
            events=len(n.P),
            signals=int(n.P.signal_date.nunique()),
            fast=bool(REGULAR),
        )
        codes = list(scores) if name == "history" else EXTENSION_CODES
        tasks = [
            j for code in codes for j in jobs_for(code) if not path_file(j).exists()
        ]
        print(name, windows[name], len(tasks), "remaining paths", flush=True)
        if tasks:
            with ProcessPoolExecutor(
                workers, mp_context=mp.get_context("fork")
            ) as pool:
                for _ in pool.map(account, tasks, chunksize=2):
                    pass
        df = pd.concat([collect(c, dates) for c in codes], ignore_index=True)
        if name == "history":
            audit = anchor_audit(df)
        parts.append(df)
    return pd.concat(parts, ignore_index=True), audit, windows


def summarize(ledger):
    records = []
    for (window, code, mode), rows in ledger.groupby(
        ["window", "code", "scenario"], sort=False
    ):
        check(len(rows) == (90 if mode == "original" else 1), "missing paths")
        y0, y1 = WINDOWS[window]
        metrics = ["annual", "sharpe", "dd", "trades", "rejections"] + list(
            map(str, range(y0.year, y1.year + 1))
        )
        if window == "history":
            metrics += ["ex1", "ex2", "ex3"]
        check(np.isfinite(rows[metrics].to_numpy()).all(), "invalid metrics")
        records.append(
            dict(
                window=window,
                code=code,
                parent=parent(code),
                scenario=mode,
                accounts=len(rows),
                passed=int(rows.passed.sum()) if window == "history" else None,
                **rows[metrics].mean().to_dict(),
            )
        )
    by_key = {(r["window"], r["code"], r["scenario"]): r for r in records}
    for r in records:
        p = by_key[r["window"], r["parent"], r["scenario"]]
        metrics = ["annual", "sharpe", "dd"] + (
            ["2026"] if r["window"] == "extension" else ["ex3", "passed"]
        )
        for metric in metrics:
            r["delta_" + metric] = r[metric] - p[metric]
    return pd.DataFrame(records)


def render(summary):
    headers = {
        "extension": [
            "年化",
            "Sharpe",
            "最大回撤",
            "2024",
            "2025",
            "2026 至 7/24",
            "年化差 pp",
            "Sharpe 差",
            "回撤差 pp",
        ],
        "history": [
            "年化",
            "Sharpe",
            "最大回撤",
            "去一年",
            "去两年",
            "去三年",
            "达标",
            "年化差 pp",
            "Sharpe 差",
            "回撤差 pp",
        ],
    }
    out = [
        "**独立账户，2024 年首个交易日至 2026 年 7 月 24 日**",
        "各方案重新以 30 万元启动，2026 年列是年内累计收益。窗口不足四个完整年度，不报告去三年年化或据此定义的达标数。",
    ]
    for name in ["extension", "history"]:
        if name == "history":
            out.extend(
                [
                    "**历史同口径复核，2018 年 1 月 2 日至 2025 年 12 月 31 日**",
                    "连续持仓跨年。A P1 的原 90 个账户复核年化、Sharpe、回撤、去一至三年年化和达标数，均与原始归档一致。此段与开发期及独立账户均有重合。",
                ]
            )
        header = ["组合", "口径"] + headers[name]
        lines = [
            "| " + " | ".join(row) + " |"
            for row in [header, ["---"] + ["---:"] * (len(header) - 1)]
        ]
        for _, r in summary[summary.window == name].iterrows():
            c = r.code
            title = c[0] + " " + c[-2:] + (" + " + c[2:-3] if c != parent(c) else "")
            cells = [
                title,
                "原 90" if r.scenario == "original" else "十种子",
                f"{r.annual:.2%}",
                f"{r.sharpe:.3f}",
                f"{r.dd:.2%}",
            ]
            if name == "extension":
                cells += [f"{r[y]:.2%}" for y in ["2024", "2025", "2026"]]
            else:
                cells += [f"{r[k]:.2%}" for k in ["ex1", "ex2", "ex3"]] + [
                    f"{int(r.passed)}/{int(r.accounts)}"
                ]
            cells += (
                ["—"] * 3
                if c == parent(c)
                else [
                    f"{100 * r.delta_annual:+.2f}",
                    f"{r.delta_sharpe:+.3f}",
                    f"{100 * r.delta_dd:+.2f}",
                ]
            )
            lines.append("| " + " | ".join(cells) + " |")
        out.append("\n".join(lines))
    out += [
        "差值相对同底座、同参数和同种子口径计算。回撤差为正代表回撤收窄。十种子为一个确定性账户。历史延伸区间已有研究观察，不能当作全新的前瞻盲测。",
        "[逐年与配对结果](holdout.csv) · [历史参照复核](anchor_reconciliation.csv)",
    ]
    return "\n\n".join(out) + "\n"


def run(workers, resume):
    global EXTENSION_CODES
    check(workers >= 1, "workers")
    identity = authorization()
    resume_guard(WORK / "opened.json", resume, identity)
    EXTENSION_CODES = list(
        dict.fromkeys(v for c in identity["approved"] for v in (parent(c), c))
    )
    panel = load_panel(identity)
    scores = predict(panel, identity, workers)
    ledger, audit, windows = ledgers(panel, scores, workers)
    summary = summarize(ledger)
    put(OUT / "holdout_accounts.csv", ledger.to_csv(index=False))
    put(OUT / "anchor_reconciliation.csv", audit.to_csv(index=False))
    put(OUT / "holdout.csv", summary.to_csv(index=False))
    put(OUT / "HOLDOUT.md", render(summary))
    put_json(
        CLOSE,
        dict(
            **identity,
            windows=windows,
            prediction=read(WORK / "predictions.json"),
            files={
                filename: sha(OUT / filename)
                for filename in (
                    "holdout_accounts.csv",
                    "anchor_reconciliation.csv",
                    "holdout.csv",
                    "HOLDOUT.md",
                )
            },
            paths=len(ledger),
            PRODUCTION_CONFIG_CHANGED=False,
            AUTO_PROMOTE=False,
        ),
    )
    print("Completed", len(ledger), "account paths", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=24)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume only after an interrupted run of the identical selection.",
    )
    a = p.parse_args()
    WORK.mkdir(exist_ok=True, parents=True)
    with (WORK / "run.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(a.workers, a.resume)
