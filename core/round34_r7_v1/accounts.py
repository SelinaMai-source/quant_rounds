"""Ten-only integration, original timing account, and paired reporting."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from first_board_hermes import baseline as ranker

from coalpha.fitness import moving_block_ci
from core.round27.io import write_json, write_parquet
from core.round28.train import frame_digest
from core.round30_r7_v1 import accounts as native
from core.round30_r7_v1.baseline import KEYS, SIG, fit_panel, fuse, order, read, score_model
from core.round30_r7_v1.contract import COSTS, S0, STAGES, digest
from core.round30_r7_v1.models import matches_report, params
from core.round34_r7_v1.baseline import E0
from core.round7.contract import SEEDS, TEN_HEAD
from core.round7.train import ensemble_rank_pct
from core.stock_readonly import sha256_file


def refit_head(repo, root, head, original_features, extra, name, year_first, year_last,
               *, evaluation_labels=True):
    fields = [*original_features, *extra]
    original_fit, original_candidates = [
        pd.read_parquet(root / f"data/{head.name}_{kind}.parquet",
                        filters=[("trade_date", "<", pd.Timestamp(year_last + 1, 1, 1))])
        for kind in ("train", "candidates")
    ]
    fit_data, candidates = original_fit, original_candidates
    if extra:
        values = pd.concat(extra.values(), axis=1).reset_index()
        fit_data, candidates = [frame.merge(values, on=KEYS, how="left", validate="one_to_one")
                                for frame in (original_fit, original_candidates)]
    candidates = candidates.dropna(subset=list(head.features)).sort_values(KEYS)
    if not evaluation_labels:
        candidates[head.target] = np.nan
    proof = pd.read_csv(repo / "result/round30_r7_v1/audit/matched_masks.csv")
    proof = proof.loc[proof["head"].eq(head.name) & proof["variant"].eq("base")].set_index("year")
    ensembles, manifest = [], []
    for year in range(year_first, year_last + 1):
        fit = fit_panel(head, fit_data, year)
        forecast = candidates.loc[candidates.trade_date.dt.year.eq(year)].reset_index(drop=True)
        assert frame_digest(fit[KEYS]) == proof.loc[year, "fit_mask_sha256"]
        assert frame_digest(forecast[KEYS]) == proof.loc[year, "forecast_mask_sha256"]
        assert fit[head.label_end_column].max() < pd.Timestamp(year, 1, 1)
        seeds = []
        for seed in SEEDS:
            folder = root / "private/r34_models" / head.name / name / str(year) / str(seed)
            model = folder / "models" / f"xgbranker_{year-3}_{year-1}_to_{year}.json"
            meta = folder / "identity.json"
            fit_id = digest([frame_digest(fit[KEYS + [head.target, head.label_end_column, *fields]]),
                             params(head, seed), fields, sha256_file(Path(ranker.__file__))])
            memo = read(meta) if meta.is_file() else {}
            if model.is_file() and memo.get("fit_id") == fit_id and memo.get("sha256") == sha256_file(model):
                pred = score_model(model, head, forecast, fields)
            else:
                pred, report = ranker.rolling_train_predict(
                    fit, forecast, folder, features=fields, config=ranker.RankerConfig(**params(head, seed)),
                    target=head.target, label_end_column=head.label_end_column,
                    first_prediction_year=year, last_prediction_year=year,
                    required_features=head.features, native_nan_features=list(extra))
                if not matches_report(report, head, fields, seed, year, len(fit)):
                    raise ValueError(f"{head.name} fit no longer matches the baseline mask")
                write_json(meta, {"fit_id": fit_id, "sha256": sha256_file(model)})
            pred = pred[[*SIG, "score"]].copy()
            pd.testing.assert_frame_equal(pred[SIG].rename(columns={"signal_date": "trade_date"}).sort_values(KEYS)
                                          .reset_index(drop=True), forecast[KEYS], check_exact=True)
            seeds.append(pred)
            manifest.append({"year": year, "seed": seed, "fit_id": fit_id, "model_sha256": sha256_file(model),
                             "training_rows": len(fit), "forecast_rows": len(forecast),
                             "train_maturity": str(fit[head.label_end_column].max().date()), "features": fields})
        ensembles.append(ensemble_rank_pct(seeds))
    return order(pd.concat(ensembles, ignore_index=True)), manifest


def rule_groups(rules, *, include_combinations=False):
    groups = {}
    ordered = sorted(rules, key=lambda rule: rule["factor_id"])
    for rule in ordered:
        name = f"R34_{rule['factor_id'][:12]}_{rule.get('timing') or 'TEN_ADD'}"
        groups[name] = (rule,)
    if include_combinations:
        for size in range(2, len(ordered) + 1):
            for group in combinations(ordered, size):
                groups["R34_E0_ADD_" + digest([x["factor_id"] for x in group])[:16]] = group
    return groups


def account_plans(repo, root, groups, frames, sandbox, stage, bounds=None):
    start, end = bounds or STAGES[stage]
    year_first, year_last = pd.Timestamp(start).year, pd.Timestamp(end).year
    five = pd.read_parquet(root / "private/scopes/five_base.parquet", filters=[
        ("signal_date", ">=", pd.Timestamp(year_first, 1, 1)), ("signal_date", "<", pd.Timestamp(year_last + 1, 1, 1)),
    ])
    gaps = pd.read_parquet(root / "data/risk_panel.parquet", columns=[*SIG, "d1_open_gap"])
    archive = root / "private/strategies" / E0
    base = pd.read_parquet(archive / "pre_risk_fused.parquet").loc[lambda x: x.signal_date.between(start, end)]
    risk = pd.read_parquet(archive / "daily_risk.parquet")
    identity = read(root / "audit/baseline_signal_manifest.json")
    from coalpha.factor import Factor
    from core.round34_r7_v1.core_combinations import _timing

    indexed = {rule["factor_id"]: rule for group in groups.values() for rule in group}
    stock, timing, forecasts, output = {}, {}, {}, {}
    for tag, rule in indexed.items():
        factor = Factor.from_dict(rule)
        values = sandbox.compute(factor, frames["day" if factor.kind == "TIMING_DAY" else "stock"])
        if factor.kind == "TIMING_DAY":
            timing[tag] = (rule, values)
        else:
            field = "r34_" + tag[:16]
            raw = values.rename(columns={"date": "trade_date"}).set_index(KEYS).value
            stock[tag] = (field, raw.mul(rule["direction"]).rename(field))

    for code, group in groups.items():
        members = [rule["factor_id"] for rule in group]
        stock_keys = tuple(key for key in members if key in stock)
        if stock_keys:
            if stock_keys not in forecasts:
                ten, manifest = refit_head(repo, root, TEN_HEAD, TEN_HEAD.features,
                                           dict(stock[key] for key in stock_keys),
                                           "e0-plus-" + digest(stock_keys)[:16], year_first, year_last)
                forecasts[stock_keys] = (fuse(five, ten, gaps), manifest)
            raw, manifest = forecasts[stock_keys]
        else:
            raw = base
            manifest = []
        plans = _timing(raw.loc[raw.signal_date.between(start, end)], risk,
                        [timing[key] for key in members if key in timing])
        folder = root / "private/strategies" / code
        write_parquet(folder / f"{stage}-signals.parquet", plans)
        write_json(root / "audit" / f"{code}-{stage}-models.json", manifest)
        execution = {
            "model_identity": digest([identity["model_identity"], manifest]),
            "data_version": digest([identity["data_version"], members,
                                    sha256_file(folder / f"{stage}-signals.parquet")]),
            "risk_state_sha256": identity["risk_state_sha256"],
        }
        output[code] = (plans, execution)
    return output


def selection_accounts(repo, root, groups, frames, sandbox, args, bounds):
    if not groups:
        return {}
    stage = "e0_native_selection"
    plans = account_plans(repo, root, groups, frames, sandbox, stage, bounds)
    base = pd.read_parquet(root / "private/strategies" / E0 / "signals.parquet",
                           filters=[("signal_date", "<=", pd.Timestamp(bounds[1]))])
    plans[E0] = (base, read(root / "audit/baseline_signal_manifest.json"))
    stages = native.STAGES
    native.STAGES = stages | {stage: bounds}
    try:
        run_stage(root, stage, plans, args.workers, args.resume, fees=(S0,))
    finally:
        native.STAGES = stages
    books = root / stage / "books" / S0
    baseline = read(books / E0 / "summary.json")["terminal_nav"]
    scores = {}
    for name in groups:
        nav = read(books / name / "summary.json")["terminal_nav"]
        scores[name] = {"e0_terminal_nav": baseline, "terminal_nav": nav, "wealth_delta": nav - baseline}
    return scores


def screen_against_e0(repo, root, rules, frames, sandbox, args, bounds):
    groups = rule_groups(rules)
    scores = selection_accounts(repo, root, groups, frames, sandbox, args, bounds)
    return {group[0]["factor_id"]: scores[name] for name, group in groups.items()}


def run_stage(root, stage, plans, workers, resume, fees=COSTS):
    native.ROOT, native.RESUME = root, resume
    if native.MARKET is None:
        native.setup_market(root, read(root / "audit/inherited_data.json"))
    for code, (signals, identity) in plans.items():
        native.SIGNALS[code] = signals
        native.IDENTITIES[code] = identity
    tasks = [(stage, fee, code) for fee in fees for code in plans]
    if tasks:
        with ProcessPoolExecutor(min(workers, len(tasks)), mp_context=get_context("fork")) as pool:
            list(pool.map(partial(native._book, baseline=E0), tasks))


def _span(nav, start, end):
    span = nav.loc[nav.trade_date.between(start, end)]
    if span.empty:
        return None
    previous = nav.loc[nav.trade_date.lt(start), "total_asset"]
    initial = previous.iloc[-1] if len(previous) else 300_000.
    wealth = span.total_asset.to_numpy()
    returns = pd.Series(wealth / np.r_[initial, wealth[:-1]] - 1)
    std = returns.std(ddof=1)
    distance = (span.trade_date.iloc[-1] - span.trade_date.iloc[0]).days
    return {"starting_nav": float(initial), "terminal_nav": float(wealth[-1]),
            "return": float(wealth[-1] / initial - 1),
            "cagr": float((wealth[-1] / initial) ** (365.25 / distance) - 1) if distance else None,
            "sharpe": float(returns.mean() / std * np.sqrt(252)) if np.isfinite(std) and std > 0 else None,
            "max_drawdown": float((wealth / np.maximum.accumulate(np.r_[initial, wealth])[1:] - 1).min()),
            "avg_capital_use": float((span.market_value / span.total_asset).mean()), "sessions": len(span)}


def _plans(a, b):
    cols = ["signal_date", "selection_rank", "instrument_id", "allocation_multiplier"]
    pair = a[cols].merge(b[cols], on=cols[:2], how="outer", suffixes=("_e0", "_new"), validate="one_to_one")
    changed = pair.instrument_id_e0.fillna("").ne(pair.instrument_id_new.fillna(""))
    mult = pair.allocation_multiplier_e0.fillna(0).ne(pair.allocation_multiplier_new.fillna(0))
    return {"top1_changed_days": int(pair.loc[changed & pair.selection_rank.eq(1), "signal_date"].nunique()),
            "top2_changed_days": int(pair.loc[changed & pair.selection_rank.eq(2), "signal_date"].nunique()),
            "multiplier_changed_days": int(pair.loc[mult, "signal_date"].nunique())}


def summarize(root, stage, code, fee, comparator=E0):
    base, case = (root / stage / "books" / fee / key for key in (comparator, code))
    a, b = (pd.read_parquet(folder / "nav.parquet") for folder in (base, case))
    pd.testing.assert_series_equal(a.trade_date, b.trade_date, check_exact=True)
    compare = b.daily_return - a.daily_return
    changed = b.total_asset.diff().fillna(0).sub(a.total_asset.diff().fillna(0))
    monthly_delta = changed.groupby(b.trade_date.dt.to_period("M")).sum()
    positive = monthly_delta[monthly_delta > 0]
    groups = {}
    for freq in ("Y", "M"):
        groups[freq] = {str(key): _span(b, part.trade_date.min(), part.trade_date.max())
                        for key, part in b.groupby(b.trade_date.dt.to_period(freq), sort=True)}
    if stage == next(iter(STAGES)):
        segments = {"development": ("2018-01-01", "2021-12-31"), "selection": ("2022-01-01", "2023-12-31"),
                    "historical_check": ("2024-01-01", "2025-12-31")}
    else:
        segments = {"historical_extension": STAGES[stage]}
    attribution = _plans(pd.read_parquet(base / "plans.parquet"), pd.read_parquet(case / "plans.parquet"))
    for label, filename in (("orders", "orders.parquet"), ("fills", "trades.parquet"),
                            ("rejections", "rejections.parquet")):
        for key, folder in (("e0", base), ("new", case)):
            table = pd.read_parquet(folder / filename)
            attribution[f"{key}_{label}_count"] = len(table)
            if label == "orders":
                attribution[f"{key}_order_states"] = {str(k): int(v) for k, v in table.status.value_counts().items()}
    a_trades, b_trades = (pd.read_parquet(folder / "trades.parquet") for folder in (base, case))
    keys = ["signal_date", "instrument_id"]
    sizes = a_trades[keys + ["initial_quantity", "net_pnl"]].merge(
        b_trades[keys + ["initial_quantity", "net_pnl"]], on=keys, how="outer",
        suffixes=("_e0", "_new"), indicator=True, validate="one_to_one")
    common = sizes.loc[sizes["_merge"].eq("both")]
    different = common.initial_quantity_e0.ne(common.initial_quantity_new)
    old_terminal, new_terminal = (pd.read_parquet(folder / "terminal.parquet") for folder in (base, case))
    terminal_delta = float(new_terminal.get("unrealized_pnl", pd.Series(dtype=float)).sum()
                           - old_terminal.get("unrealized_pnl", pd.Series(dtype=float)).sum())
    closed_delta = float(b_trades.net_pnl.sum() - a_trades.net_pnl.sum())
    attribution |= {
        "common_closed_trades": len(common), "common_quantity_changes": int(different.sum()),
        "common_quantity_changed_net_delta": float((common.loc[different, "net_pnl_new"] -
                                                    common.loc[different, "net_pnl_e0"]).sum()),
        "common_same_quantity_net_delta": float((common.loc[~different, "net_pnl_new"] -
                                                  common.loc[~different, "net_pnl_e0"]).sum()),
        "removed_position_net_pnl": float(sizes.loc[sizes["_merge"].eq("left_only"), "net_pnl_e0"].sum()),
        "added_position_net_pnl": float(sizes.loc[sizes["_merge"].eq("right_only"), "net_pnl_new"].sum()),
        "terminal_unrealized_delta": terminal_delta, "closed_realized_delta": closed_delta,
        "reconciliation_residual_cny": float(b.total_asset.iloc[-1] - a.total_asset.iloc[-1])
        - terminal_delta - closed_delta,
    }
    for key, folder, nav in (("e0", base, a), ("new", case, b)):
        costs = pd.read_parquet(folder / "costs.parquet")
        valuation = costs.merge(nav[["trade_date", "total_asset"]], on="trade_date", validate="many_to_one")
        attribution[f"{key}_daily_turnover_mean"] = float(valuation.notional.div(valuation.total_asset)
                                                           .groupby(valuation.trade_date).sum().sum() / len(nav))
        attribution[f"{key}_cost_cny"] = float(costs[["commission", "transfer_fee", "stamp_tax", "slippage_cost"]]
                                                .fillna(0).sum().sum())
    return {
        "stage": stage, "experiment": code, "fee": fee,
        "e0": read(base / "summary.json"), "account": read(case / "summary.json"),
        "wealth_delta": float(b.total_asset.iloc[-1] - a.total_asset.iloc[-1]),
        "actual_economic_dates": int(changed.abs().gt(1e-8).sum()),
        "daily_return_delta_ci95": moving_block_ci(compare, size=20, draws=2000),
        "largest_positive_month_share": float(positive.max() / positive.sum()) if len(positive) else None,
        "periods": {name: {"e0": _span(a, *bounds), "account": _span(b, *bounds),
                           "daily_return_delta_ci95": moving_block_ci(compare.loc[b.trade_date.between(*bounds)]),
                           "actual_economic_dates": int(changed.loc[b.trade_date.between(*bounds)].abs().gt(1e-8).sum())}
                    for name, bounds in segments.items()},
        "calendar_periods": groups, "attribution": attribution,
    }


def verdict(s1, s2):
    check = s1["periods"]["historical_check"]
    ci = (check["daily_return_delta_ci95"], s2["daily_return_delta_ci95"])
    if min(check["actual_economic_dates"], s2["actual_economic_dates"]) < 20 or any(x is None for x in ci):
        return "INSUFFICIENT_EVIDENCE"
    if check["account"]["return"] <= check["e0"]["return"] or s2["wealth_delta"] <= 0:
        return "REJECT"
    if any(x[0] <= 0 for x in ci) or any(
        x["largest_positive_month_share"] is None or x["largest_positive_month_share"] > .5 for x in (s1, s2)
    ):
        return "INSUFFICIENT_EVIDENCE"
    return "PAPER_TRADE_CANDIDATE"
