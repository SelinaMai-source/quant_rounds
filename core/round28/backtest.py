"""Compose the frozen v5 overlay and execute it in the native two-sleeve engine."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from first_board_hermes import fixed_sleeve_backtest as official

from core.local_executor import round7_fixed_sleeve_config, run_local_fixed_sleeve_backtest
from core.round2.overlays import breadth_tier_multiplier
from core.round7.blend import fuse_predictions
from core.round7.contract import GAP_FLOOR
from core.round8.contract import B01A
from core.round8.geometry import build_geometry
from core.round8.overlays import apply_rank_multipliers, confidence_from_kind, product_date
from core.round9.allocator import b03_nav, nav_to_mult, sep_bucket
from core.round15.runner import apply_top2_veto
from core.round16.backtest import factor_signal_dates
from core.round27.io import write_json, write_parquet
from core.stock_readonly import sha256_file

from .contract import COSTS, E0, FEATURES, INITIAL, MAIN, REPO, STAGES, digest
from .data import calendar, sources

KEYS = ["signal_date", "instrument_id"]
MARKET = None
OVERLAYS = {}
ROOT = None
RUN_RESUME = True
EXECUTION_VERSION = None


def overlay(five, ten, gaps, breadth, veto):
    alpha = fuse_predictions(five.rename(columns={"score": "score_five"}),
                             ten.rename(columns={"score": "score_ten"}), gaps)
    heads = five.rename(columns={"score": "five_score"}).merge(
        ten.rename(columns={"score": "ten_score"}), on=KEYS, validate="one_to_one")
    heads = heads.merge(gaps, on=KEYS, validate="one_to_one")
    heads = heads.loc[heads["d1_open_gap"].ge(GAP_FLOOR)]
    geo = build_geometry(alpha, heads=heads)
    common = product_date(breadth, confidence_from_kind("v2", geo))
    allocation = b03_nav(geo["head_state"], sep_bucket(geo["top2_minus_median_p250"]))
    return apply_top2_veto(apply_rank_multipliers(alpha, common, top2_extra=nav_to_mult(allocation)), veto)


def make_overlays(prepared, root):
    gaps = pd.read_parquet(root / "private" / "gaps.parquet")
    ctx = pd.read_parquet(prepared / "context.parquet")
    ctx["trade_date"] = pd.to_datetime(ctx["trade_date"])
    breadth = breadth_tier_multiplier(ctx.set_index("trade_date")["market_up_ratio"], B01A["t1"], B01A["t2"], B01A["t3"])
    option = pd.read_parquet(prepared / "option_factors_daily.parquet")
    veto = factor_signal_dates(option, "PUT_SKEW25")
    files = {file.stem: file for file in sorted((root / "private" / "scopes").glob("*.parquet"))}
    predictions = {name: pd.read_parquet(path) for name, path in files.items()}
    experiments = MAIN.copy()
    experiments.update({f"R28_{factor}_{head.upper()}_{mode.upper()}":
                        (f"{factor}_{mode}" if head == "five" else "base",
                         f"{factor}_{mode}" if head == "ten" else "base")
                        for factor in FEATURES for head in ("five", "ten") for mode in ("remove", "replace")
                        if f"{head}_{factor}_{mode}" in predictions})
    for experiment, (five, ten) in experiments.items():
        frame = overlay(predictions[f"five_{five}"], predictions[f"ten_{ten}"], gaps, breadth, veto)
        OVERLAYS[experiment] = frame.sort_values(["signal_date", "score", "instrument_id"],
                                                  ascending=[True, False, True], kind="stable")
    write_json(root / "audit" / "execution_experiments.json", {
        "experiments": experiments, "definition": "v5, same candidate filters, no-refill, B03/O01",
        "veto_events_per_year": {str(y): int((veto.year == y).sum()) for y in sorted(set(veto.year))},
        "corporate_actions_execution": "Original v5 raw-price accounting, same as historical v5 and Round27 replay",
    })
    return experiments


def plan_frame(scores):
    plans = scores.groupby("signal_date", sort=False).head(2).copy()
    plans["selection_rank"] = plans.groupby("signal_date", sort=False).cumcount() + 1
    return plans[KEYS + ["selection_rank", "score", "allocation_multiplier"]]


def account_metrics(result, sessions):
    nav = result["nav"].copy()
    trades = result["trades"]
    costs = result["costs"]
    terminal = result["terminal"]
    if not pd.DatetimeIndex(nav["trade_date"]).equals(sessions):
        raise AssertionError("execution session coverage does not match the exchange calendar")
    initial = float(INITIAL)
    if nav["total_asset"].iloc[0] != initial or nav["market_value"].iloc[0] != 0:
        raise AssertionError("phase did not start as an independent cash book")
    nav["daily_return"] = nav["total_asset"] / nav["total_asset"].shift(fill_value=initial) - 1
    nav["drawdown"] = nav["total_asset"] / nav["total_asset"].cummax().clip(lower=initial) - 1
    low = nav["drawdown"].idxmin()
    high = nav.loc[:low, "total_asset"].idxmax()
    next_recovery = nav.loc[low:, "total_asset"].ge(nav.loc[high, "total_asset"])
    recovery = nav.loc[next_recovery.index[next_recovery][0], "trade_date"] if next_recovery.any() else None
    final = float(nav["total_asset"].iloc[-1])
    total = final / initial - 1
    drawdown = float(nav.loc[low, "drawdown"])
    n_returns = len(nav) - 1
    daily = nav.iloc[1:]["daily_return"]
    if len(trades):
        for key in ("signal_date", "entry_date", "actual_exit_date"):
            if not trades[key].isin(sessions).all():
                raise AssertionError(f"{key} crosses the phase boundary")
    turnover = float(costs.loc[costs["side"].eq("buy"), "notional"].sum()) if len(costs) else 0
    turnover += float((trades["exit_price"] * trades["exit_quantity"]).sum()) if len(trades) else 0
    exposure = (nav["market_value"] / nav["total_asset"]).mean()
    if abs(final - initial - float(trades["net_pnl"].sum()) - float(terminal["unrealized_pnl"].sum())) > 1e-5:
        raise AssertionError("closed and marked-open PnL do not reconcile to NAV")
    note = result["report"]["metrics"]
    fee_cols = ["commission", "transfer_fee", "stamp_tax", "slippage_cost"]
    cost_parts = {key: float(costs[key].sum()) if len(costs) else 0.0 for key in fee_cols}
    nav["initial_valuation"] = False
    nav.loc[0, "initial_valuation"] = True
    return nav, {"status": "COMPLETE", "terminal_nav": final, "total_return": total,
                 "cagr": float((1 + total) ** (252 / n_returns) - 1),
                 "sharpe": float(daily.mean() / daily.std(ddof=1) * np.sqrt(252)) if daily.std(ddof=1) > 0 else 0.0,
                 "max_dd": drawdown, "dd_peak": str(nav.loc[high, "trade_date"].date()),
                 "dd_trough": str(nav.loc[low, "trade_date"].date()),
                 "dd_recovery": str(recovery.date()) if recovery is not None else None,
                 "completed_trades": len(trades), "win_rate": note["trade_win_rate"],
                 "mean_trade_net": note["mean_trade_return"], "average_holding_sessions": note["average_holding_sessions"],
                 "turnover": turnover / nav["total_asset"].mean(), "average_exposure": float(exposure),
                 "average_cash_ratio": float(1 - exposure), "trading_costs": sum(cost_parts.values()),
                 "rejected_orders": len(result["rejections"]), "terminal_positions": len(terminal),
                 "unrealized_pnl": float(terminal["unrealized_pnl"].sum()), "initial_nav": initial,
                 "valuation_rows": len(nav), "daily_returns": n_returns,
                 "start_session": str(sessions[0].date()), "end_session": str(sessions[-1].date()),
                 "buy_fills": int(costs["side"].eq("buy").sum()) if len(costs) else 0, **cost_parts}


def orders(result, plan, sessions):
    buys = result["costs"].loc[result["costs"]["side"].eq("buy")].rename(columns={"trade_date": "execution_date"})
    join_key = KEYS + ["selection_rank"]
    rows = plan.merge(buys.drop(columns=["allocation_multiplier"], errors="ignore"), on=join_key,
                      how="left", validate="one_to_one")
    rejected = result["rejections"]
    if not rejected.empty:
        fail = rejected.loc[rejected["event"].eq("buy_rejected"), KEYS + ["reason"]]
        rows = rows.merge(fail, on=KEYS, how="left", validate="one_to_one")
    else:
        rows["reason"] = pd.NA
    at = sessions.get_indexer(rows["signal_date"])
    bound = at + 1 < len(sessions)
    execution = np.full(len(rows), np.datetime64("NaT"), dtype="datetime64[ns]")
    execution[bound] = sessions[at[bound]+1].to_numpy()
    rows["scheduled_date"] = execution
    rows["side"] = "buy"
    rows["status"] = np.where(rows["quantity"].notna(), "FILLED", np.where(bound, "REJECTED", "OUTSIDE_PHASE"))
    rows.loc[~bound, "reason"] = "D+1_OUTSIDE_PHASE"
    trades = result["trades"]
    if len(trades):
        sells = trades[KEYS + ["actual_exit_date", "exit_quantity", "exit_price", "cohort_id", "sleeve_id"]].rename(
            columns={"actual_exit_date": "execution_date", "exit_quantity": "quantity", "exit_price": "price"})
        sells = sells.assign(side="sell", status="FILLED")
        rows = pd.concat([rows, sells], ignore_index=True)
    if len(rejected):
        delayed = rejected.loc[rejected["event"].isin(["sell_rejected", "sell_open_rejected"])]
        rows = pd.concat([rows, delayed.assign(side="sell", status="REJECTED")], ignore_index=True)
    return rows


def _execute(task):
    stage, experiment, fee, start, end, sessions = task
    folder = ROOT / stage / "books" / fee / experiment
    marker = folder / "summary.json"
    scores = OVERLAYS[experiment]
    scores = scores.loc[scores["signal_date"].between(start, end)].reset_index(drop=True)
    identity = digest({"execution_version": EXECUTION_VERSION, "phase": stage, "scenario": fee,
                       "scores": pd.util.hash_pandas_object(scores, index=False).to_list()})
    if RUN_RESUME and marker.exists():
        state = json.loads(marker.read_text())
        if state["book_key"] == identity and all((folder / label).is_file() for label in state["books"]):
            return state
    started = time.monotonic()
    result = run_local_fixed_sleeve_backtest(
        scores, MARKET, config=round7_fixed_sleeve_config(),
        start_date=start, end_date=end, validation_hooks={**COSTS[fee], "allow_terminal_open": True},
    )
    trades, position = result["trades"], result["positions"]
    if trades.empty:
        trades = trades.reindex(columns=["net_pnl"])
    else:
        trades["net_pnl"] = trades["sell_proceeds"] - trades["buy_cost"] + trades["cash_dividend"]
    result["trades"] = trades
    result["terminal"] = (position.loc[position["trade_date"].eq(sessions[-1])].copy()
                          if not position.empty else position).reindex(
                              columns=list(dict.fromkeys([*position.columns, "unrealized_pnl"])))
    result["plans"] = plan_frame(scores)
    result["orders"] = orders(result, result["plans"], sessions)
    nav, metrics = account_metrics(result, sessions)
    result["nav"] = nav
    ledger = {}
    for name, frame in result.items():
        if isinstance(frame, pd.DataFrame):
            path = folder / f"{name}.parquet"
            write_parquet(path, frame)
            ledger[path.name] = {"sha256": sha256_file(path), "rows": len(frame), "bytes": path.stat().st_size}
    write_json(folder / "engine_report.json", result["report"])
    state = {**metrics, "stage": stage, "experiment": experiment, "fee": fee,
             "primary_comparator_id": E0, "book_key": identity, "books": ledger,
             "run_seconds": round(time.monotonic() - started, 3)}
    write_json(marker, state)
    return state


def execute(project, root, workers, resume):
    global MARKET, ROOT, RUN_RESUME, EXECUTION_VERSION
    ROOT, RUN_RESUME = root, resume
    old, new, prepared = sources(project)
    day_index = calendar(old, new)
    experiments = make_overlays(prepared, root)
    engine_path = Path(official.__file__).resolve()
    if not engine_path.is_relative_to(REPO):
        raise RuntimeError("The project-vendored official engine is required for the terminal-boundary option")
    EXECUTION_VERSION = digest({
        "engine": sha256_file(engine_path),
        "application": sha256_file(Path(__file__)),
        "data": sha256_file(root / "data" / "market.parquet"),
        "registration": sha256_file(root / "audit" / "preregistration.json"),
    })
    market = pd.read_parquet(root / "data" / "market.parquet")
    MARKET = official.prepare_fixed_sleeve_market(market)
    del market
    # Queue each stage's S0 first, then its actual execution-cost stresses.
    for stage, (start, end) in STAGES.items():
        days = day_index[(day_index >= start) & (day_index <= end)]
        tasks = [(stage, experiment, fee, start, end, days) for fee in COSTS for experiment in experiments]
        progress = []
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
            for state in pool.map(_execute, tasks):
                progress.append(state)
                print(stage, state["experiment"], state["fee"], state["status"],
                      f"Sharpe={state['sharpe']:.4f} / NAV={state['terminal_nav']:.2f}", flush=True)
        write_json(root / stage / "book_index.json", progress)
