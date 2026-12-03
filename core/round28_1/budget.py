"""The two prespecified native replays with frozen E0 sizing fractions."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json

import numpy as np
import pandas as pd

from core.round27.io import write_json
from core.round28.backtest import overlay
from core.round28.contract import COSTS, STAGES
from core.round28.data import sources
from core.round7.contract import SEEDS
from core.round7.train import assert_seed_rank_invariance, ensemble_rank_pct
from core.round2.overlays import breadth_tier_multiplier
from core.round8.contract import B01A
from core.round16.backtest import factor_signal_dates
from core.stock_readonly import sha256_file

from .contract import COUNTERFACTUAL, FIVE, REFERENCE, SLOT
from .shared import account, ledger_index

MARKET = None
SCORES = {}
ROOT = OLD = None
RESUME = True


def validated_scope(source, head, variant):
    """Recreate ensemble from verified seed artifacts and verify saved OOF scope."""
    rows = pd.read_csv(source / "audit/model_hashes.csv")
    fits = rows.loc[rows["head"].eq(head) & rows["variant"].eq(variant)]
    outputs = []
    for year, group in fits.groupby("year"):
        group = group.set_index("seed")
        individual = [pd.read_parquet(source / f"private/models/{group.loc[s, 'cache_id']}/predictions.parquet") for s in SEEDS]
        assert_seed_rank_invariance(individual)
        outputs.append(ensemble_rank_pct(individual))
    expected = pd.concat(outputs, ignore_index=True)
    actual = pd.read_parquet(source / "private/scopes" / f"{head}_{variant}.parquet")
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    return expected


def overlays(project, previous, variants=("base", "F1", "F2", "F3")):
    _, _, prepared = sources(project)
    gap = pd.read_parquet(previous / "private/gaps.parquet")
    ctx = pd.read_parquet(prepared / "context.parquet").set_index("trade_date")
    breadth = breadth_tier_multiplier(ctx["market_up_ratio"], B01A["t1"], B01A["t2"], B01A["t3"])
    veto = factor_signal_dates(pd.read_parquet(prepared / "option_factors_daily.parquet"), "PUT_SKEW25")
    ten = validated_scope(previous, "ten", "base")
    result = {}
    for v in variants:
        code = REFERENCE if v == "base" else FIVE[v]
        score = overlay(validated_scope(previous, "five", v), ten, gap, breadth, veto)
        result[code] = score.sort_values(["signal_date", "score", "instrument_id"], ascending=[True, False, True], kind="stable")
    return result


def _trace_job(item):
    stage, fee = item
    tag = "R28_E0_SIZING_TRACE"
    base = account(ROOT, MARKET, stage, fee, tag, SCORES[REFERENCE], REFERENCE, trace=True, resume=RESUME)
    original = OLD / stage / "books" / fee / REFERENCE
    this = ROOT / stage / "books" / fee / tag
    for name in ("nav", "trades", "rejections", "costs", "plans"):
        pd.testing.assert_frame_equal(pd.read_parquet(original / f"{name}.parquet"),
                                      pd.read_parquet(this / f"{name}.parquet"), check_exact=True)
    sizing = pd.read_parquet(this / "sizing.parquet")
    if not np.allclose(sizing["target_fraction"] * sizing["sizing_portfolio_nav"], sizing["target_budget"], rtol=1e-15, atol=1e-9):
        raise AssertionError("pre-clipping target budget mismatch")
    if sizing.duplicated(SLOT).any():
        raise AssertionError("ambiguous native budget slots")
    fractions = sizing.set_index(SLOT)["target_fraction"].to_dict()
    extra = []
    for factor, tag in COUNTERFACTUAL.items():
        summary = account(ROOT, MARKET, stage, fee, tag, SCORES[FIVE[factor]], REFERENCE,
                          trace=True, fractions=fractions, resume=RESUME)
        new = pd.read_parquet(ROOT / stage / "books" / fee / tag / "sizing.parquet")
        pair = new.merge(sizing[SLOT + ["target_fraction"]], on=SLOT, validate="one_to_one", suffixes=("", "_e0"))
        if len(pair) != len(new) or not np.allclose(pair["target_fraction"], pair["target_fraction_e0"], atol=1e-14):
            raise AssertionError("candidate sizing fractions do not equal E0's exact slot")
        extra.append(summary)
    print(stage, fee, "E0 exact parity", len(sizing), flush=True)
    return base, extra


def execute(project, root, old, workers, resume):
    global MARKET, SCORES, ROOT, OLD, RESUME
    from first_board_hermes.fixed_sleeve_backtest import prepare_fixed_sleeve_market

    ROOT, OLD, RESUME = root, old, resume
    reuse = json.loads((root / "audit/round28_reuse.json").read_text())
    market = old / "data/market.parquet"
    if sha256_file(market) != reuse["market_sha256"]:
        raise ValueError("Round28 execution market changed")
    SCORES = overlays(project, old, ("base", "F1", "F2"))
    # Only names ever scheduled Top2 are needed by the execution lookup.
    # Date breadth is externally frozen and the engine breadth gate is disabled.
    covered = set(pd.concat([x.groupby("signal_date", sort=False).head(2) for x in SCORES.values()])["instrument_id"])
    bars = pd.read_parquet(market)
    MARKET = prepare_fixed_sleeve_market(bars.loc[bars["instrument_id"].isin(covered)])
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as executor:
        jobs = [(stage, fee) for stage in STAGES for fee in COSTS]
        result = list(executor.map(_trace_job, jobs))
    account_rows = [row for original, change in result for row in [original, *change]]
    ledger_index(root, account_rows)
    for stage in STAGES:
        subset = [item for item in account_rows if item["stage"] == stage]
        write_json(root / stage / "book_index.json", subset)
        records = []
        for row in subset:
            factor = next((k for k, value in COUNTERFACTUAL.items() if row["experiment"] == value), None)
            if factor is None:
                continue
            baseline = json.loads((old / stage / "books" / row["fee"] / REFERENCE / "summary.json").read_text())
            candidate = json.loads((old / stage / "books" / row["fee"] / FIVE[factor] / "summary.json").read_text())
            records.append({
                "factor": factor, "stage": stage, "fee": row["fee"], "baseline_nav": baseline["terminal_nav"],
                "native_candidate_nav": candidate["terminal_nav"], "frozen_candidate_nav": row["terminal_nav"],
                "native_vs_E0_cny": candidate["terminal_nav"] - baseline["terminal_nav"],
                "frozen_vs_E0_cny": row["terminal_nav"] - baseline["terminal_nav"],
                "native_vs_frozen_cny": candidate["terminal_nav"] - row["terminal_nav"],
                "baseline_sharpe": baseline["sharpe"], "native_sharpe": candidate["sharpe"],
                "frozen_sharpe": row["sharpe"], "frozen_cagr": row["cagr"], "frozen_max_dd": row["max_dd"],
                "frozen_completed": row["completed_trades"]})
        pd.DataFrame(records).to_csv(root / stage / "budget_replay.csv", index=False)
    write_json(root / "audit/budget_execution.json", {"status": "COMPLETE", "replays": 16, "extraction_parity": 8,
               "slot": SLOT, "pre_clipping": True, "sizing_base": "whole portfolio marked at D+1 open before cohort",
               "execution_cash": "candidate own sleeve cash and native lot/limit rules"})
