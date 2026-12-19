"""Frozen two-head, two-stage native accounts for the pure-factor comparison.

The extension uses the archived original masks, scores and market. Live signals
require the following open, so a close on the valuation cutoff is never scored.
A newly added column never enters a complete-case mask. The residual inputs are
the two heads' *unscaled*, historically fitted predictions, before reranking.
Run with the checkout's src and repository root on PYTHONPATH.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from multiprocessing import get_context
from pathlib import Path
import re

import numpy as np
import pandas as pd
import xgboost

from core import local_executor
from core.round7 import blend, risk, train
from core.round7.contract import CANDIDATE_CODE, GAP_FLOOR, SEEDS
from core.round27.io import write_json, write_parquet
from core.round28 import backtest
from core.round28.train import frame_digest
from core.round30_r7_v1 import accounts, baseline, models
from core.round30_r7_v1.baseline import KEYS, SIG, PRED, read, order, verify_hash
from core.round30_r7_v1.contract import COSTS, HEADS, digest

REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO.parents[1] / "result/round35_r7_v1"
PROOF = REPO / "result/round30_r7_v1/audit"
PRIOR = "R34_E0_R7V1"
REF = "R7_REF"
START = pd.Timestamp("2018-01-01")
CUT = pd.Timestamp("2026-07-24")
PREFIX = pd.Timestamp("2023-12-29")
MODES = ("S0", "ALLNAN", "SHUFFLE", "FUTURE")
METHODS = ("FIVE_ADD", "TEN_ADD", "BOTH_ADD", "RESID_LINEAR")
FEES = {"S0": "S0_R7_ORIGINAL", "S1": "S1_BUY_PLUS_10BP",
        "S2": "S2_BUY_PLUS_20BP", "S3": "S3_HISTORICAL_STAMP_TAX"}
STAGES = {"stage1": ("2018-01-01", "2025-12-31"), "stage2": ("2026-01-01", str(CUT.date()))}
STAGES.update({f"reset_{y}": (f"{y}-01-01", f"{y}-12-31") for y in range(2018, 2026)})
SYMBOL = "r44_added_column"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _same(a, b):
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_exact=True)


def _schedule(codes, mode):
    """Stage two is already a fresh 2026 cash account."""
    require(mode in MODES, "Invalid control")
    return [(stage, fee, code) for stage in STAGES
            if mode == "S0" or not stage.startswith("reset_")
            for fee in FEES if fee == "S0" or (mode == "S0" and not stage.startswith("reset_"))
            for code in codes]


def _check_sources():
    sources = read(PROOF / "data_sources.json")
    archived = read(SOURCE / "audit/inherited_data.json")
    require(sources["data_version"] == archived["data_version"], "Input vintage changed")
    for name, signature in archived["materialized"].items():
        require(sources["materialized"][name] == signature, "Materialized table changed")
        verify_hash(SOURCE/name, signature)
    scopes = read(PROOF / "training.json")["scopes"]
    for name in HEADS:
        file = f"{name}_base.parquet"
        require(scopes[file] == archived["baseline_scopes"][file], "Original head changed")
        verify_hash(SOURCE/"private/scopes"/file, scopes[file])
    for mod in (accounts.native, models.native):
        verify_hash(Path(mod.__file__), _source_hash(REPO / "src/first_board_hermes" / Path(mod.__file__).name))
    cfg = local_executor.round7_fixed_sleeve_config()
    require(cfg.top_k == 2 and cfg.rank_name_budget_nav_fractions == (.30, .10)
            and cfg.initial_cash == 300000 and cfg.sleeve_cash == 150000
            and cfg.exit_mode == "close_from_d2" and cfg.costs.sell_tax_bps == 5,
            "Unexpected native account specification")
    require(COSTS == {FEES["S0"]: {}, FEES["S1"]: {"buy_extra_slippage_bps": 10},
                      FEES["S2"]: {"buy_extra_slippage_bps": 20},
                      FEES["S3"]: {"historical_stamp_tax": True}}, "Cost definitions changed")
    return archived["data_version"]


def _source_hash(path):
    return baseline.sha256_file(Path(path))


def _validated_panel(frame):
    require(isinstance(frame.index, pd.MultiIndex) and list(frame.index.names) == KEYS
            and frame.index.is_unique and frame.columns.is_unique, "Invalid factor keys")
    dates, names = (frame.index.get_level_values(k) for k in KEYS)
    require(isinstance(dates, pd.DatetimeIndex) and dates.tz is None and not dates.hasnans
            and dates.normalize().equals(dates) and not names.hasnans
            and all(isinstance(i, str) for i in names), "Invalid date or instrument")
    require(not len(dates) or dates.max() <= CUT, "Post-cutoff factor values")
    frame = frame.loc[dates < CUT].sort_index().astype("float64")
    require(not np.isinf(frame.to_numpy()).any(), "Infinite factor values")
    return frame


def _input(raw, deltas, mode):
    raw = _validated_panel(raw)
    require(set(deltas) == set(HEADS), "Need both residual heads")
    require(all(isinstance(c, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,120}", c)
                for c in raw), "Unsafe factor identifier")
    corrections = {}
    for head in HEADS:
        values = _validated_panel(deltas[head])
        require(set(values) == set(raw), "Factor IDs differ across heads")
        corrections[head] = values.loc[:, raw.columns]
        observed = raw.reindex(values.index).notna()
        require(not (corrections[head].fillna(0).ne(0) & ~observed).any().any(),
                "Nonzero residual for an unavailable feature")
    if mode == "ALLNAN":
        require(raw.isna().all().all(), "ALLNAN received information")
    return raw, corrections


def _signature(series):
    x = series.rename("value").reset_index()
    return {"prefix": frame_digest(x[x.trade_date <= PREFIX]),
            "complete": frame_digest(x),
            "daily_multiset": frame_digest(x[["trade_date", "value"]].sort_values(["trade_date", "value"]))}


def _control_inputs(before, after, mode):
    require(set(before) == set(after), "Control strategies differ from main register")
    for name, now in after.items():
        old = before[name]
        if mode == "FUTURE":
            for field in ("raw", *HEADS):
                require(old[field]["prefix"] == now[field]["prefix"], "Future perturbation changed input prefix")
        if mode in ("SHUFFLE", "FUTURE"):
            require(old["raw"]["complete"] != now["raw"]["complete"], "Control had no effect on input")
        if mode == "SHUFFLE":
            require(old["raw"]["daily_multiset"] == now["raw"]["daily_multiset"],
                    "Shuffle changed daily distribution")


def _head_panel(head):
    """No realized labels in scoring. Training also excludes all 2026 exits."""
    fields = KEYS + list(head.features)
    training = pd.read_parquet(
        SOURCE/f"data/{head.name}_train.parquet", columns=fields+[head.target, head.label_end_column],
        filters=[("trade_date", ">=", pd.Timestamp("2015-01-01")),
                 ("trade_date", "<", pd.Timestamp("2026-01-01")),
                 (head.label_end_column, "<", pd.Timestamp("2026-01-01"))])
    forecast = pd.read_parquet(
        SOURCE/f"data/{head.name}_candidates.parquet", columns=fields,
        filters=[("trade_date", ">=", START), ("trade_date", "<", CUT)])
    forecast = forecast.dropna(subset=list(head.features)).sort_values(KEYS).reset_index(drop=True)
    forecast[head.target] = np.nan  # native scorer requires the placeholder
    base = pd.read_parquet(SOURCE/f"private/scopes/{head.name}_base.parquet",
                           columns=PRED, filters=[("signal_date", "<", CUT)])
    _same(forecast[KEYS], base.rename(columns={"signal_date": "trade_date"})[KEYS].sort_values(KEYS))
    require(not forecast.duplicated(KEYS).any() and not training.duplicated(KEYS).any(),
            "Duplicate training or forecast key")
    return training, forecast, base


def _folds(head, panels):
    training, forecast, _ = panels
    proof = pd.read_csv(PROOF/"matched_masks.csv")
    proof = proof[(proof.variant == "base") & (proof["head"] == head.name)].set_index("year")
    for year in range(2018, 2027):
        fit = baseline.fit_panel(head, training, year)
        score = forecast[forecast.trade_date.dt.year == year].reset_index(drop=True)
        require(fit[head.label_end_column].max() < pd.Timestamp(year, 1, 1), "Unmatured training row")
        require(frame_digest(fit[KEYS]) == proof.at[year, "fit_mask_sha256"], "Training mask drifted")
        # 2026 is the exact prefix of the authenticated full-scope forecast checked above.
        if year < 2026:
            require(frame_digest(score[KEYS]) == proof.at[year, "forecast_mask_sha256"],
                    "Forecast mask drifted")
        yield year, fit, score


def _added(frame, column):
    return frame.join(column.rename(SYMBOL), on=KEYS, validate="one_to_one")


def _fit_heads(raw, panels, cache, workers):
    """Content-addressed annual fits. Identical blank columns share real fits."""
    fingerprint = digest([_source_hash(p) for p in (models.FACTORY, models.__file__, train.__file__,
                                                    baseline.__file__)] + [xgboost.__version__, SEEDS])
    jobs, assignment = {}, {}
    for name, head in HEADS.items():
        for year, fit, score in _folds(head, panels[name]):
            for column in raw:
                a, b = _added(fit, raw[column]), _added(score, raw[column])
                variant = digest([fingerprint, name, year, frame_digest(a), frame_digest(b),
                                  [models.params(head, s) for s in SEEDS]])
                assignment[name, year, column] = variant
                if variant not in jobs:
                    jobs[variant] = (name, year, variant, SYMBOL, a, b, {}, {}, cache, cache, True)
    predictions, training = {}, []
    if jobs:
        with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
            for (_, _, variant), frame, rows, _ in pool.map(models._one, jobs.values()):
                require(tuple(row["seed"] for row in rows) == SEEDS, "Missing model seed")
                predictions[variant] = frame
                training.extend(rows)
    result, mapping = {}, []
    for k, v in assignment.items():
        mapping.append(dict(head=k[0], year=k[1], factor=k[2], fit_id=v))
    for name in HEADS:
        for column in raw:
            scores = pd.concat([predictions[assignment[name, y, column]]
                                for y in range(2018, 2027)], ignore_index=True)
            result[name, column] = order(scores)
    return result, training, mapping


def _overlay(base, forecast, delta):
    """The scale denominator includes zero corrections on eligible missing rows."""
    eligible = forecast.loc[forecast.d1_open_gap.ge(GAP_FLOOR), KEYS].copy()
    correction = delta.reindex(pd.MultiIndex.from_frame(eligible)).fillna(0).to_numpy()
    values = pd.Series(correction, index=eligible.index)
    sd = values.groupby(eligible.trade_date).transform("std")
    eligible["delta"] = (.02 * values / sd.where(sd.gt(1e-8))).fillna(0).clip(-.06, .06)
    z = base.merge(eligible.rename(columns={"trade_date": "signal_date"}), on=SIG,
                   how="left", validate="one_to_one")
    z["score"] += z.pop("delta").fillna(0)
    return z


def _risk_inputs():
    panel = pd.read_parquet(SOURCE/"data/risk_panel.parquet", filters=[("signal_date", "<", CUT)])
    # The historical field name is retained. Its contents come from the open
    # quote, never an exit label. Verify the provenance before scoring style.
    open_input = pd.read_parquet(SOURCE/"data/opening_quotes.parquet",
                                 columns=KEYS+["known_gap", "open_reason", "entry_date"],
                                 filters=[("trade_date", "<", CUT)])
    require(open_input.entry_date.notna().all() and open_input.entry_date.max() <= CUT
            and (open_input.entry_date > open_input.trade_date).all(), "Open outside the test calendar")
    expected = open_input.drop(columns="entry_date").rename(
        columns={"trade_date": "signal_date", "known_gap": "d1_open_gap",
                 "open_reason": "label_reject_reason"})
    _same(expected.sort_values(SIG), panel.sort_values(SIG))
    context = pd.read_parquet(SOURCE/"data/context.parquet", filters=[("trade_date", "<=", CUT)])
    return panel[SIG+["d1_open_gap"]], context, risk.auction_and_style(panel)


def _plan(five, ten, inputs):
    gaps, context, shared = inputs
    alpha = baseline.fuse(five, ten, gaps)
    signals, state, rules = baseline.scale(alpha, context, shared, frozen=True)
    require((rules["style_low_threshold"], rules["auction_high_threshold"]) ==
            (.32333333333333336, .5993333333333334), "Sizing thresholds changed")
    return {"pre_risk_fused": alpha, "daily_risk": state, "signals": signals}


def _prefix(frame, end):
    return frame_digest(frame.loc[frame.signal_date <= end])


def _signal_manifest(parts):
    return {key: {"prefix": _prefix(frame, PREFIX), "complete": _prefix(frame, CUT)}
            for key, frame in parts.items()}


def _plans(raw, corrections, panels, added, mode, target, original):
    inputs = _risk_inputs()
    base = {h: p[2] for h, p in panels.items()}
    jobs = {REF: (base["five"], base["ten"])}
    for column in raw:
        both = tuple(added[h, column] for h in ("five", "ten"))
        overlay = tuple(_overlay(base[h], panels[h][1], corrections[h][column]) for h in ("five", "ten"))
        for method, pair in zip(METHODS, ((both[0], base["ten"]), (base["five"], both[1]), both, overlay), strict=True):
            jobs[f"{column}__{method}"] = pair

    signals, receipts = {}, {}
    for code, (five, ten) in jobs.items():
        parts = _plan(five, ten, inputs)
        if code == REF:
            for key, frame in parts.items():
                old = pd.read_parquet(SOURCE/f"private/strategies/{PRIOR}/{key}.parquet",
                                      filters=[("signal_date", "<", CUT)])
                _same(frame, old)
        elif mode == "ALLNAN":
            _same(five, base["five"])
            _same(ten, base["ten"])
            _same(parts["signals"], signals[REF])
        pieces = dict(five=five, ten=ten, **parts)
        receipt = _signal_manifest(pieces)
        if mode == "FUTURE":
            for k, v in receipt.items():
                require(original[code][k]["prefix"] == v["prefix"], "Future data altered score or risk prefix")
        for key, frame in pieces.items():
            write_parquet(target/"signals"/code/f"{key}.parquet", frame)
        signals[code] = parts["signals"]
        receipts[code] = receipt
    return signals, receipts


@lru_cache(maxsize=1)
def _market(version):
    bars = pd.read_parquet(SOURCE/"data/market.parquet", filters=[("trade_date", "<=", CUT)])
    prepared = accounts.native.prepare_fixed_sleeve_market(bars)
    require(prepared.market_lookup.index.is_unique and prepared.calendar[-1] == CUT,
            "Incorrect market coverage")
    return prepared


def _init_worker(market, root, domain, plans, identities):
    # Bind the historical book runner exclusively inside worker processes.
    accounts.MARKET, accounts.ROOT, accounts.DOMAIN = market, root, domain
    accounts.SIGNALS, accounts.IDENTITIES = plans, identities
    accounts.STAGES, accounts.RESUME = STAGES, True


def _ledger_folder(root, task):
    stage, fee, code = task
    return root/stage/"books"/FEES[fee]/code


def _daily(nav, trades):
    output = nav[["trade_date", "total_asset", "daily_return"]].copy().reset_index(drop=True)
    require(output.trade_date.is_monotonic_increasing and output.trade_date.is_unique
            and output.total_asset.iloc[0] == 300000 and output.trade_date.max() <= CUT,
            "Account calendar or initial capital changed")
    expected = output.total_asset / output.total_asset.shift(fill_value=300000) - 1
    np.testing.assert_array_equal(output.daily_return, expected)
    require(trades.actual_exit_date.isin(output.trade_date).all() and trades.net_pnl.notna().all(),
            "Out-of-stage exit used")
    by_exit = trades.net_pnl.gt(0).groupby(trades.actual_exit_date)
    output["trades"] = output.trade_date.map(by_exit.size()).fillna(0).astype(int)
    output["wins"] = output.trade_date.map(by_exit.sum()).fillna(0).astype(int)
    return output


def _read_verified(target, task, receipt):
    stage, fee, code = task
    folder = _ledger_folder(target, task)
    required = {k+".parquet" for k in ("nav", "trades", "orders", "cashflows", "costs", "positions",
                                        "rejections", "sleeve_states", "plans", "terminal")}
    require(receipt["baseline_strategy_id"] == CANDIDATE_CODE and receipt["status"] == "COMPLETE"
            and receipt["initial_nav"] == 300000 and receipt["experiment_id"] == code
            and receipt["stage"] == stage and receipt["fee"] == FEES[fee]
            and required.issubset(receipt["books"]) and accounts.verify_identity(receipt, folder),
            "Native ledger verification failed")
    nav = pd.read_parquet(folder/"nav.parquet")
    trades = pd.read_parquet(folder/"trades.parquet", columns=["actual_exit_date", "net_pnl"])
    daily = _daily(nav, trades)
    require(daily.trades.sum() == receipt["completed_trades"]
            and daily.total_asset.iloc[-1] == receipt["terminal_nav"]
            and daily.trade_date.between(*STAGES[stage]).all(), "Account totals or dates changed")
    return daily


def _verify_original(task, target):
    stage, fee, _ = task
    prior = {"stage1": "stage1_2018_2025", "stage2": "stage2_2026_0101_1130"}[stage]
    old = SOURCE/prior/"books"/FEES[fee]/PRIOR
    hashes = read(SOURCE/"audit/e0_parity.json")[f"{prior}/{FEES[fee]}"]
    require(hashes["status"] == "EXACT", "Original account not verified")
    verify_hash(old/"nav.parquet", hashes["nav_sha256"])
    new = _ledger_folder(target, task)
    date_columns = {"nav": "trade_date", "trades": "actual_exit_date", "costs": "trade_date"}
    for file, date in date_columns.items():
        previous = pd.read_parquet(old/f"{file}.parquet", filters=[(date, "<=", CUT)])
        _same(pd.read_parquet(new/f"{file}.parquet"), previous)


def _verify_controls(results, mode, out):
    for (code, stage, fee), daily in results.items():
        if mode == "ALLNAN":
            _same(daily, results[REF, stage, fee])
        elif mode == "FUTURE" and stage == "stage1":
            original = pd.read_parquet(out/"S0"/"daily"/stage/fee/f"{code}.parquet")
            _same(original.loc[original.trade_date <= PREFIX], daily.loc[daily.trade_date <= PREFIX])


def _books(target, mode, version, domain, plans, inputs, forecasts, workers):
    identities = {}
    for code in plans:
        raw = inputs.get(code.rsplit("__", 1)[0])
        identities[code] = {"data_version": version,
                            "model_identity": digest([domain, mode, raw, forecasts[code]]),
                            "risk_state_sha256": forecasts[code]["daily_risk"]["complete"]}
    tasks = _schedule(plans, mode)
    native_tasks = [(s, FEES[f], c) for s, f, c in tasks]
    market = _market(version)
    with ProcessPoolExecutor(
        min(workers, len(tasks)), mp_context=get_context("fork"), initializer=_init_worker,
        initargs=(market, target, domain, plans, identities)
    ) as pool:
        records = list(pool.map(partial(accounts._book, baseline=REF), native_tasks))
    results, books = {}, []
    for task, (receipt, _) in zip(tasks, records, strict=True):
        stage, fee, code = task
        daily = _read_verified(target, task, receipt)
        if code == REF and not stage.startswith("reset_"):
            _verify_original(task, target)
        destination = target/"daily"/stage/fee/f"{code}.parquet"
        write_parquet(destination, daily)
        results[code, stage, fee] = daily
        books.append({"code": code, "stage": stage, "fee": fee,
                      "book": receipt["book_key"], "daily_sha256": _source_hash(destination),
                      "summary_sha256": _source_hash(_ledger_folder(target, task)/"summary.json")})
    _verify_controls(results, mode, target.parent)
    return results, books


def run(raw, deltas, out, *, mode="S0", workers=7, cutoff="2026-07-24"):
    """Return daily frames keyed by (code, stage, fee), with wins by actual exit day.

    Pass unmodified factors, null factors, a same-day shuffle, or a suffix
    perturbation separately. Both residual heads must be recomputed by the
    caller on the corresponding inputs. The model cache spans all four calls.
    """
    out = Path(out).resolve()
    require(out == REPO/"result/round44/private/accounts", "Unexpected private account location")
    require(pd.Timestamp(cutoff) == CUT and mode in MODES and workers >= 1, "Unregistered account request")
    frozen = out.parent.parent/"frozen_manifest.json"
    require(frozen.is_file() and read(frozen), "The experiment must be frozen first")
    raw, deltas = _input(raw, deltas, mode)
    inputs = {col: {"raw": _signature(raw[col]), **{h: _signature(deltas[h][col]) for h in HEADS}}
              for col in raw}
    version = _check_sources()
    hashes = [_source_hash(p) for p in (frozen, __file__, models.FACTORY, accounts.native.__file__,
                                       models.__file__, accounts.__file__, baseline.__file__,
                                       local_executor.__file__, backtest.__file__, risk.__file__,
                                       train.__file__, blend.__file__)]
    domain = digest([hashes, version, STAGES, COSTS, xgboost.__version__, pd.__version__, np.__version__])
    original = {}
    if mode != "S0":
        main = read(out/"S0"/"run.json")
        require(main["domain"] == domain and main["mode"] == "S0", "Control wiring differs from main")
        _control_inputs(main["inputs"], inputs, mode)
        original = main["signals"]
    target = out/mode
    panels = {name: _head_panel(head) for name, head in HEADS.items()}
    added, fits, assignment = _fit_heads(raw, panels, out/"model_cache", workers)
    write_json(target/"fits.json", {"fits": fits, "assignment": assignment})
    plans, forecasts = _plans(raw, deltas, panels, added, mode, target, original)
    result, books = _books(target, mode, version, domain, plans, inputs, forecasts, workers)
    write_json(target/"run.json", {
        "mode": mode, "domain": domain, "data_version": version, "cutoff": str(CUT.date()),
        "inputs": inputs, "signals": forecasts, "books": books, "registered_factors": list(raw),
        "fits_sha256": _source_hash(target/"fits.json"), "unique_seed_models": len(fits),
        "verified_cash_accounts": len(books), "forecast_label_access": False,
        "baseline_tied_to_archived_nav_trades_costs": True,
        "prefix_verified_through": str(PREFIX.date()) if mode == "FUTURE" else None,
        "blank_model_parity_verified": mode == "ALLNAN",
    })
    return result
