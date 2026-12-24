"""Continuous and annual cash-reset native accounts for the development certificate."""

from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import pandas as pd
from core.round44 import stats
from .contract import (
    n,
    H,
    FIELDS,
    KEYS,
    OUT,
    P,
    END,
    YEARS,
    SEEDS,
    REF,
    FLAGS,
    check,
    freeze,
    load,
    sha,
    dev,
    permitted,
)
from .screen import oriented, aggregate


def rotated(z, seed):
    if seed == 0:
        return z.copy()
    rng = np.random.default_rng(seed)
    a = z.to_numpy(copy=True)
    for positions in z.groupby(level=0, sort=True).indices.values():
        observed = positions[np.isfinite(a[positions])]
        a[observed] = rng.permutation(a[observed])
    return pd.Series(a, index=z.index, name=z.name)


def folds(training, forecast, years):
    for year in years:
        tr = n.baseline.fit_panel(H, training, year)
        te = forecast[forecast.trade_date.dt.year.eq(year)].sort_values(KEYS, ignore_index=True)
        check(
            len(tr) > 0
            and len(te) > 0
            and tr[H.label_end_column].max() < pd.Timestamp(year, 1, 1),
            "maturity",
        )
        rel = n.models.native.daily_relevance(
            tr, target=H.target, n_bins=H.rank_n_bins
        ).to_numpy(dtype=np.int32)
        yield year, tr, te, rel, tr.trade_date.factorize(sort=True)[0].astype(np.int32)


def fit(split, remove=None, x=None):
    fields = [k for k in FIELDS if k != remove]
    check(len(fields) == (13 if remove else 14), "invalid deletion")
    out = []
    for year, tr, te, rel, qid in split:
        matrices = []
        for df in (tr, te):
            m = df[fields].to_numpy(dtype=np.float32)
            if x is not None:
                add = x.reindex(pd.MultiIndex.from_frame(df[KEYS])).to_numpy(np.float32)
                m = np.column_stack([m, add])
            check(m.shape[1] == 14 and not np.isinf(m).any(), "input")
            matrices.append(m)
        parts = []
        keys = te[KEYS].rename(columns={"trade_date": "signal_date"})
        for seed in n.SEEDS:
            params = n.models.params(H, seed)
            check(
                params.pop("rank_n_bins") == H.rank_n_bins
                and params["subsample"] == params["colsample_bytree"] == 1,
                "sampling",
            )
            model = n.xgboost.XGBRanker(**params)
            model.fit(matrices[0], rel, qid=qid, verbose=False)
            check(model.get_booster().num_boosted_rounds() == 100, "tree count")
            parts.append(keys.assign(score=model.predict(matrices[1])))
        n.train.assert_seed_rank_invariance(parts)
        out.append(n.train.ensemble_rank_pct(parts))
    return n.order(pd.concat(out, ignore_index=True)[n.PRED])


def book(signals, market, first, last, fee="S0", cut=END):
    lo = pd.Timestamp(first, 1, 1)
    hi = min(cut, pd.Timestamp(last, 12, 31))
    df = signals.loc[signals.signal_date.between(lo, hi)].reset_index(drop=True)
    config = n.local_executor.round7_fixed_sleeve_config(exit_mode="close_from_d2")
    check(
        config.top_k == 2
        and config.rank_name_budget_nav_fractions == (0.3, 0.1)
        and config.initial_cash == 300000
        and config.sleeve_cash == 150000
        and config.costs.sell_tax_bps == 5,
        "config",
    )
    r = n.local_executor.run_local_fixed_sleeve_backtest(
        df,
        market,
        start_date=lo.date(),
        end_date=hi.date(),
        config=config,
        validation_hooks={"allow_terminal_open": True, **n.COSTS[n.FEES[fee]]},
    )
    nav, t, m = r["nav"].copy(), r["trades"].copy(), r["report"]["metrics"]
    calendar = pd.DatetimeIndex(market.calendar)
    check(
        pd.DatetimeIndex(nav.trade_date).equals(calendar[(calendar >= lo) & (calendar <= hi)])
        and nav.total_asset.iloc[0] == 300000
        and nav.market_value.iloc[0] == 0,
        "calendar or cash",
    )
    check(
        m["max_live_sleeves"] <= 2
        and min(m["minimum_sleeve_cash"], m["minimum_cash"]) >= -1e-9
        and m["asset_identity_max_abs"] <= 1e-6,
        "account reconciliation",
    )
    for col in ["signal_date", "entry_date", "actual_exit_date"]:
        check(t[col].between(lo, hi).all(), "out-of-period trade")
    nav["daily_return"] = nav.total_asset / nav.total_asset.shift(fill_value=300000) - 1
    daily = n._daily(nav, t.assign(net_pnl=t.sell_proceeds - t.buy_cost + t.cash_dividend))
    met, _ = stats._slice(daily, first, last)
    return daily, t, dict(met, terminal_positions=m["terminal_positions"])


def run_one(job):
    plan, seed = job
    name = plan["code"]
    if name == REF:
        five = FIVE
    else:
        x = rotated(aggregate(VALUES, plan["inputs"]), seed)
        five = fit(FOLDS, plan["remove"], x)
    n._same(five[n.SIG].sort_values(n.SIG), FIVE[n.SIG].sort_values(n.SIG))
    parts = n._plan(five, TEN, INPUT)
    if name == REF:
        for key, frame in parts.items():
            n._same(frame, dev("old_" + key))
    key = name + "_" + str(seed)
    root = P / "books" / key
    root.mkdir(parents=True, exist_ok=True)
    periods = [(2018, 2023)] + ([] if seed else [(y, y) for y in YEARS])
    results = []
    for a, b in periods:
        d, t, m = book(parts["signals"], MARKET, a, b)
        if a != b and name == REF:
            for u, v in [
                (d[["trade_date", "total_asset"]], dev("reference_nav")),
                (t, dev("reference_trades")[t.columns]),
            ]:
                pd.testing.assert_frame_equal(
                    u.reset_index(drop=True),
                    v.reset_index(drop=True),
                    check_exact=True,
                    check_dtype=False,
                )
            check(
                abs(m["sharpe"] - 1.2868) < 0.0001 and m["trades"] == 1501,
                "development reference",
            )
        file = root / f"{a}-{b}.parquet"
        d.to_parquet(file, index=False)
        if not seed:
            t.to_parquet(root / f"{a}-{b}-trades.parquet", index=False)
        results.append(
            dict(
                code=name,
                seed=seed,
                period="dev" if a != b else str(a),
                **m,
                daily_sha256=sha(file),
                five_digest=n.frame_digest(five),
                ten_digest=n.frame_digest(TEN),
            )
        )
    print(key, results[0]["sharpe"], flush=True)
    return results


def lock(table, registry):
    out = []
    primary = table[table.seed.eq(0)]
    base = primary[primary.code.eq(REF)].set_index("period")
    ref = base.loc["dev"].to_dict()
    for plan in registry:
        if not plan["inputs"]:
            out.append(dict(**plan, decision="BLOCKED", authorized=False))
            continue
        code = plan["code"]
        observed = primary[primary.code.eq(code)].set_index("period")
        check(len(observed) == 7 and set(observed.index) == set(base.index), "annual coverage")
        r = observed.loc["dev"].to_dict()
        delta = (observed.net_return - base.net_return).drop("dev")
        null = table[(table.code == code) & (table.seed != 0)]
        check(len(null) == 50 and set(null.seed) == set(SEEDS), "missing permutation")
        check(np.isfinite(null.sharpe).all() and np.isfinite(r["sharpe"]), "invalid Sharpe")
        rank = 1 + int((null.sharpe >= r["sharpe"]).sum())
        m = dict(
            code=code,
            sharpe=r["sharpe"],
            cagr=r["cagr"],
            max_dd=r["max_dd"],
            wins_year=int((delta > 1e-12).sum()),
            ties=int((delta.abs() <= 1e-12).sum()),
            loss_year=int((delta < -1e-12).sum()),
            rank=rank,
            p_randomization=rank / 51,
        )
        out.append(
            dict(**m, checks=permitted(m, ref), decision="STOPPED_AT_DEV", authorized=False)
        )
    passed = [v for v in out if "checks" in v and all(v["checks"].values())]
    for row in sorted(passed, key=lambda r: (-r["sharpe"], r["code"]))[:3]:
        row.update(decision="ADMITTED", authorized=True)
    allowed = [r["code"] for r in out if r["authorized"]]
    freeze(
        OUT / "development_lock.json",
        dict(
            **FLAGS,
            baseline=n.CANDIDATE_CODE,
            manifest_sha256=sha(OUT / "frozen_manifest.json"),
            results_sha256=sha(OUT / "accounts.csv"),
            ref=ref,
            candidates=out,
            approved=allowed,
            last_observation=str(END.date()),
        ),
    )


def parity():
    n.baseline.assert_scores(fit(FOLDS), FIVE)


def main(workers):
    global FIVE, TEN, MARKET, INPUT, FOLDS, VALUES
    check(not (OUT / "development_lock.json").exists(), "already sealed")
    manifest = load(OUT / "frozen_manifest.json")
    for k, f in [
        ("protocol", "protocol.json"),
        ("data", "data_audit.json"),
        ("screen", "screen.csv"),
    ]:
        check(sha(OUT / f) == manifest[k], k)
    registry = manifest["registry"]
    check(len(registry) == 4, "registration")
    FIVE = dev("five")
    TEN = dev("ten")
    panel = dev("risk")
    INPUT = (panel[n.SIG + ["d1_open_gap"]], dev("context"), n.risk.auction_and_style(panel))
    MARKET = n.accounts.native.prepare_fixed_sleeve_market(dev("market"), ma_window=5)
    check(MARKET.market_lookup.index.is_unique and MARKET.calendar[-1] == END, "market")
    FOLDS = list(folds(dev("train"), dev("forecast"), YEARS))
    VALUES = oriented()
    reference = run_one(({"code": REF}, 0))
    with ProcessPoolExecutor(1, mp_context=get_context("fork")) as one:
        one.submit(parity).result()
    print(
        "Exact Five refit, Ten scores, original plan, daily NAV and closed trades", flush=True
    )
    jobs = [(p, s) for s in [0, *SEEDS] for p in registry if p["inputs"]]
    records = reference.copy()
    if jobs:
        with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as executor:
            for item in executor.map(run_one, jobs):
                records.extend(item)
    table = pd.DataFrame(records)
    check(
        table.ten_digest.nunique() == 1
        and not table.duplicated(["code", "seed", "period"]).any(),
        "ledger integrity",
    )
    table.to_csv(OUT / "accounts.csv", index=False)
    lock(table, registry)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    main(parser.parse_args().workers)
