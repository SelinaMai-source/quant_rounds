"""Score with the frozen 2026 heads and compose the six original allocations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..replay_round7.inject import load_locked_alpha
from ..round2.overlays import breadth_tier_multiplier
from ..round7.blend import fuse_predictions
from ..round7.contract import FIVE_HEAD, GAP_FLOOR, SEEDS, TEN_HEAD
from ..round7.risk import compute_daily_allocations, score_top2_days
from ..round7.train import assert_seed_rank_invariance, ensemble_rank_pct
from ..round8.contract import B01A
from ..round8.geometry import build_geometry, eligible_heads
from ..round8.overlays import apply_rank_multipliers, confidence_from_kind, product_date
from ..round9.allocator import b03_nav, nav_to_mult, sep_bucket
from ..round9.contract import DISAGREE_MULT
from ..round15.runner import apply_top2_veto
from ..round16.backtest import factor_signal_dates
from ..round23_5.builders import RULES, apply_weights, rule_frame
from ..round23_5.oof_validation import load_components
from .io import KEYS, IncompleteInputs

MODEL_NAME = "xgbranker_2023_2025_to_2026.json"
PORTFOLIO = (
    ("baseline_v1", "R7_FS01122_DUAL90_10_CLEAN", "双头 90/10 + clean_risk + Top2 30/10，`close_from_d2`"),
    ("baseline_v2", "R4_E_top1_minus_median", "双头 90/10 + B01a × top1−median 底 20%×0.5 + Top2 30/10"),
    ("baseline_v3", "R8_E02", "v2 + 双头分歧只乘 Top2"),
    ("baseline_v4", "R9_B03", "v2 + B03 Top2 预算替换（A 0/5/10、B 0/0/5、C 0/0/0）"),
    ("baseline_v5", "R16_O01", "v4 + 滞后 PUT_SKEW25 高分位 Top2 veto"),
    ("P1 Nardari", "P1_BASE_A099", "规则效用组合 α=0.99 + B03/O01，2026 年 v5 权重 100%"),
)


def _ordered(frame):
    return frame.sort_values(["signal_date", "score", "instrument_id"], ascending=[True, False, True], kind="stable")


def score_heads(candidates: pd.DataFrame, model_root: Path):
    from xgboost import XGBRanker

    out = {}
    for head in (FIVE_HEAD, TEN_HEAD):
        work = candidates.replace([np.inf, -np.inf], np.nan).dropna(subset=list(head.features))
        pred = work[KEYS].copy()
        if pred.empty:
            raise IncompleteInputs(f"{head.name} 没有特征齐全的候选")
        features = work[list(head.features)].to_numpy(dtype=np.float32)
        seed_frames = []
        for seed in SEEDS:
            model = XGBRanker(n_jobs=2)
            model.load_model(model_root / head.name / f"seed{seed}" / "models" / MODEL_NAME)
            scored = pred.assign(score=model.predict(features))
            seed_frames.append(scored)
        assert_seed_rank_invariance(seed_frames)
        out[head.name] = ensemble_rank_pct(seed_frames)
    return out["five"], out["ten"]


def eligible_forward_heads(five, ten, gaps):
    joined = five.rename(columns={"score": "five_score"}).merge(
        ten.rename(columns={"score": "ten_score"}), on=KEYS, validate="one_to_one",
    )
    joined = joined.merge(gaps, on=KEYS, how="left", validate="one_to_one")
    values = joined["d1_open_gap"]
    return joined.loc[np.isfinite(values) & values.ge(GAP_FLOOR)].copy()


def blend_forward(five, ten, gaps):
    return fuse_predictions(
        five.rename(columns={"score": "score_five"}),
        ten.rename(columns={"score": "score_ten"}),
        gaps,
    )


def frozen_p1_weights(path):
    weights = pd.read_csv(path)
    weights = weights.loc[weights["experiment_id"].eq("P1_BASE_A099")].set_index("year")
    if not weights.index.is_unique or weights.loc[2026, RULES].tolist() != [1.0, 0.0, 0.0, 0.0]:
        raise IncompleteInputs("P1 2026 冻结权重与 Round 23.5 不一致")
    return weights[RULES].to_dict("index")


def p1_scores(weights, forward_heads=None):
    components = load_components()
    if forward_heads is not None:
        forward = forward_heads[KEYS + ["five_score", "ten_score"]].copy()
        forward["pct_five"] = forward.groupby("signal_date")["five_score"].rank(method="average", pct=True)
        forward["pct_ten"] = forward.groupby("signal_date")["ten_score"].rank(method="average", pct=True)
        forward["v5"] = 0.90 * forward["pct_ten"] + 0.10 * forward["pct_five"]
        forward["lgbm_five"] = np.nan
        forward["lgbm_ten"] = np.nan
        components = pd.concat([components, forward], ignore_index=True)
    return _ordered(apply_weights(rule_frame(components), weights)[[*KEYS, "score"]])


def build_overlays(alpha, heads, risk_panel, context, option_factors, p1):
    """Run the original multipliers on explicit inputs without stale global caches."""
    alpha = _ordered(alpha)
    market = breadth_tier_multiplier(
        context.set_index("trade_date")["market_up_ratio"], B01A["t1"], B01A["t2"], B01A["t3"],
    )
    states, thresholds = compute_daily_allocations(score_top2_days(alpha, risk_panel), context)
    active = states.loc[states["allocation_multiplier"].gt(0), ["signal_date", "allocation_multiplier"]]
    v1 = alpha.merge(active, on="signal_date", validate="many_to_one")

    geometry = build_geometry(alpha, heads=heads)
    size = product_date(market, confidence_from_kind("v2", geometry))
    v2 = apply_rank_multipliers(alpha, size)
    v3 = apply_rank_multipliers(alpha, size, top2_extra=geometry["head_state"].map(DISAGREE_MULT))

    def b03(scores, geo):
        size = product_date(market, confidence_from_kind("v2", geo))
        allocation = b03_nav(geo["head_state"], sep_bucket(geo["top2_minus_median_p250"]))
        return apply_rank_multipliers(scores, size, top2_extra=nav_to_mult(allocation))

    v4 = b03(alpha, geometry)
    veto = factor_signal_dates(option_factors, "PUT_SKEW25")
    v5 = apply_top2_veto(v4, veto)
    nardari = apply_top2_veto(b03(p1, build_geometry(p1, heads=heads)), veto)
    return [v1, v2, v3, v4, v5, nardari], {"clean_risk_thresholds": thresholds, "o01_dates": veto}


def original_signal_inputs():
    panel = pd.read_parquet(
        TEN_HEAD.panel_dir / "candidate_panel.parquet",
        columns=["trade_date", "instrument_id", "d1_open_gap", "label_reject_reason"],
    ).rename(columns={"trade_date": "signal_date"})
    return load_locked_alpha(), eligible_heads(), panel
