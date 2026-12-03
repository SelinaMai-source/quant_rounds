"""Frozen Round 28 experiment matrix and reproducibility identifiers."""

import hashlib
import json
from pathlib import Path

from core.round7.contract import FIVE_HEAD, SEEDS, TEN_HEAD, model_parameters

REPO = Path(__file__).resolve().parents[2]
BASE = "a507fcb38b6bd3abcffbdb42add55849e5b724d0"
BRIDGE = "2026-07-02"
CUTOFF = "2026-11-30"
BEGIN = "2013-01-01"
INITIAL = 300_000
HEADS = {"five": FIVE_HEAD, "ten": TEN_HEAD}
FEATURES = {
    "F1": "pre_event_cto20",
    "F2": "t1_profit_supply",
    "F3": "overhead_cost_mass",
}
STAGES = {
    "stage1_2018_2025": ("2018-01-01", "2025-12-31"),
    "stage2_2026_0101_1130": ("2026-01-01", CUTOFF),
}
COSTS = {
    "ROUND7_FLAT_5BP": {},
    "S1_BUY_PLUS_10BP": {"buy_extra_slippage_bps": 10},
    "S2_BUY_PLUS_20BP": {"buy_extra_slippage_bps": 20},
    "HISTORICAL_FEE_CORRECTED": {"historical_stamp_tax": True},
}
E0 = "R28_E0"
MAIN = {
    E0: ("base", "base"),
    **{
        f"R28_{factor}_{scope}_ADD": (
            factor if scope != "TEN" else "base",
            factor if scope != "FIVE" else "base",
        )
        for factor in FEATURES for scope in ("FIVE", "TEN", "BOTH")
    },
}
BOOT = {"replications": 5000, "block_sessions": 20, "seed": 17}
RULES = {
    "F1": {"formula": "mean(open_s * adj_s / (close_s-1 * adj_s-1) - 1)", "direction": 1,
           "window": "D-20..D-1 with D-21 close", "valid_min": 15,
           "prior_touched_limit": "exclude at 0.005 CNY half-tick; unverified bounds excluded"},
    "F2": {"formula": "(close * volume - amount) / (circulating_shares * close)", "direction": -1,
           "window": "D", "vwap": "amount CNY / volume shares; OHLC band with 0.005 CNY tolerance"},
    "F3": {"formula": "sum(q_s * product(1-q_u, u>s) * 1[C_D < VWAP_s*adj_s/adj_D <= C_D*(1+ell_D)]) / sum(weights)",
           "direction": -1, "window": "D-251..D", "q": "clip V/F only above 1; explicit zero-volume suspension q=0",
           "ell": "same-day historical limit pair, matched against board and ST regime"},
}
SHARES = "Hermes equ_shares_change.FLOAT_SHARES, event effective and announcement strictly prior (date precision)"
ADJUSTMENT = "positive vendor post multiplier; change validated using historical previous close/reference close or announced effective corporate action for resumed quotes"
REPLACE_RHO = 0.60


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def preregistration(canonical_gate):
    return {
        "round": 28, "base_sha": BASE, "bridge_first_rebuilt_candidate_day": BRIDGE,
        "factors": RULES, "feature_names": FEATURES, "shares": SHARES, "adjustment": ADJUSTMENT,
        "vwap_price_tolerance_cny": 0.005, "adjustment_step_relative_tolerance": 0.003,
        "market_data_first_day": BEGIN, "market_data_end": CUTOFF,
        "mask": "Original head complete cases only, even when replacing; new features use native NaN; no indicators",
        "heads": {name: {"features": head.features, "label": head.target, "maturity": head.label_end_column,
                         "bins": head.rank_n_bins, "eval_metric": head.eval_metric}
                  for name, head in HEADS.items()},
        "seeds": SEEDS, "model_parameters": model_parameters(SEEDS[0]),
        "train": "exact past three calendar years and maturity strictly before January 1 of forecast year",
        "forecast": "2026 uses 2023–2025 only; fixed extension; no fitting or experiment selection on 2026",
        "phase": STAGES, "capital": INITIAL, "strategy": "dual90_10_gap_floor → B03 B01a × confidence × nine-cell allocation → O01",
        "information": "OPEN_INFORMATION for canonical d1_open_gap; added factors at signal-day close",
        "main_experiments": MAIN, "primary_comparator_id": E0, "cost_scenarios": COSTS,
        "replacement": {"criterion": "largest absolute training-fold pooled Spearman on original complete cases",
                        "threshold": REPLACE_RHO, "fallback": E0, "tie": "feature order"},
        "statistics": BOOT, "economic_gate": canonical_gate, "economic_gate_sha256": digest(canonical_gate),
        "CURRENT_BASELINE_CHANGED": False, "PRODUCTION_CONFIG_CHANGED": False, "AUTO_PROMOTE": False,
    }
