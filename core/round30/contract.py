"""Frozen Round30 universe, model, treatments and statistical thresholds."""

from core.paths import FS00263_FEATURES, PROJECT_ROOT, stock_path
from core.round28.contract import BOOT, STAGES

BASE = "70ed5365c50f526b35cf29f4981ae8f445f82a69"
REPO = PROJECT_ROOT
CURRENT_RESEARCH_BASELINE = "baseline_v1"
REFERENCE_ID = "R1_00_baseline"
DEPRECATED_RESEARCH_BASELINE = "baseline_v5"
AUTO_PROMOTE_CANDIDATE = False
FLAGS = {"CURRENT_RESEARCH_BASELINE": CURRENT_RESEARCH_BASELINE, "REFERENCE_ID": REFERENCE_ID,
         "DEPRECATED_RESEARCH_BASELINE": DEPRECATED_RESEARCH_BASELINE, "AUTO_PROMOTE_CANDIDATE": AUTO_PROMOTE_CANDIDATE,
         "PRODUCTION_CONFIG_CHANGED": False}
TRIAL = "fs00263"
CAPACITY = "n50_d2"
SEEDS = (17, 42, 73, 101, 202)
TARGET = "label_exit_rule_net"
MATURITY = "actual_exit_date"
E0 = "R30_E0_V1"
ARCHIVE = stock_path("runs/first_board_factor_search_5000_v1")
SEED_ROOT = ARCHIVE / f"predictions/{CAPACITY}"
ENSEMBLE = ARCHIVE / f"ensembles/{CAPACITY}/ensemble_rank_pct_5seed/{TRIAL}"
BACKTEST = ARCHIVE / f"backtests/{CAPACITY}/ensemble_rank_pct_5seed/{TRIAL}/top1_both_gates_nav30pct_v1/report.json"
OLD_START = "2018-01-01"
OLD_SCORE_CUTOFF = "2026-06-01"
OLD_MARKET_CUTOFF = "2026-07-24"
OOS_BRIDGE = "2026-07-02"
S0 = "S0_V1_ORIGINAL"
COSTS = {
    S0: {},
    "S1_BUY_PLUS_10BP": {"buy_extra_slippage_bps": 10},
    "S2_BUY_PLUS_20BP": {"buy_extra_slippage_bps": 20},
    "S3_HISTORICAL_STAMP_TAX": {"historical_stamp_tax": True},
}
MIGRATED = {
    "F1": "pre_event_cto20", "F2": "t1_profit_supply", "F3": "overhead_cost_mass",
    "G1": "r29_lmsw_c2_252", "G2": "r29_apl_beta60", "G3": "r29_pre_salience10", "G4": "r29_pre_turnover_cv20",
}
NEW = {
    "R30_N1_CHL20_ADD": "r30_chl20",
    "R30_N2_LEADER_OC_ADD": "r30_leader_oc_d",
    "R30_N3_RSKEW_ADD": "r30_rskew_d",
}
ECONOMIC = {**{f"R30_M_{x}_ADD": v for x, v in MIGRATED.items()}, **NEW}
NOISE = "R30_D0_HASH_NOISE"
NOISE_COLUMN = "r30_hash_noise_v1"
EXPERIMENTS = {E0: None, **ECONOMIC, NOISE: NOISE_COLUMN}
CONTROLS = {
    "r30_chl20": ("lag20_vol", "lag20_turn", "lag_log_float_cap"),
    "r30_leader_oc_d": ("ind_first_board_count_log", "ind_stock_seal_quality_rank", "r30_market_oc_d"),
    "r30_rskew_d": ("fb_limit_close_minute_ratio", "r30_d_realized_variance", "r30_d_stock_oc"),
}
DIRECTIONS = {**{MIGRATED[k]: d for k, d in zip(MIGRATED, (1, -1, -1, 1, -1, -1, -1), strict=True)},
              **dict(zip(NEW.values(), (-1, 1, -1), strict=True))}
FROZEN_GATES = {"delta_sharpe_strictly_gt": .05, "delta_calendar_cagr_gte": .01, "relative_terminal_wealth_gte": .01,
                "max_drawdown_worsens_lte": .02, "filled_top1_identity_change": True, "positive_relative_every_fee": True,
                "positive_without_2024_2025": True}
FORMULAS = {
    "r30_chl20": {"window": "D-20..D-1", "pairs": "t=D-20..D-2", "minimum_pairs": 12,
                 "formula": "mean(2*sqrt(max((c_t-eta_t)*(c_t-eta_(t+1)),0)))",
                 "price": "logged fully verified adjusted H/L/C, nonzero ranges, no raw limit-touch TICK_TOL=0.00500001"},
    "r30_leader_oc_d": {"PIT": "known and effective industry, total CNY market cap, ST and listing at D-1",
                       "industry": "original SW L1 layer, historical published SW taxonomy and V2021 from its official effective date",
                       "leaders": "ceil(0.30*n), descending market cap then stock code, frozen at D-1",
                       "formula": "mean(log(close_D/open_D)) after excluding self, invalid, suspended, and limit-touched; n>=3; no refill"},
    "r30_rskew_d": {"time": "Asia/Shanghai 48 five-minute periods from official daily open; start-time minute bars",
                    "formula": "sqrt(48)*sum(log(P[k]/P[k-1])**3)/(sum(log(P[k]/P[k-1])**2)**1.5)",
                    "validity": "exact 240 minute slots, positive prices, EOD close reconciliation, missing bar unknown, RV>0"},
    NOISE_COLUMN: "int(sha256('R30_NOISE_V1|YYYY-MM-DD|instrument_id').hexdigest()[:13],16)/16**13",
}


def specification(identity, sources):
    return {**FLAGS, "source_round29_sha": BASE, "model": identity["model_params"], "feature_order": FS00263_FEATURES,
            "label": TARGET, "label_end": MATURITY, "seeds": SEEDS, "five_bin": True,
            "fit": "Y-3..Y-1, label effective before Y; only original six-column complete cases, new NaNs passed natively",
            "aggregation": "mean daily percentile rank with average ties, instrument tie-break",
            "execution": identity["native_config"], "gap": "D+1 open / D raw close - 1 after Top1",
            "stages": STAGES, "fees": COSTS, "experiments": EXPERIMENTS, "migrated_sources": sources, "formulas": FORMULAS,
            "controls": CONTROLS, "directions": DIRECTIONS,
            "statistics": {**BOOT, "spa_holm_family": list(ECONOMIC), "noise_excluded": True},
            "economic_gate": FROZEN_GATES, "seed_account_trigger": "candidate passes both phases, then compare candidate and E0 five original S0 seeds",
            "cagr": "(last NAV / initial NAV)**(365.25/calendar_elapsed_days)-1"}
