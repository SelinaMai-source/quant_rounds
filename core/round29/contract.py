"""Frozen Round29 treatment family and data/diagnostic contract."""

from core.round28.contract import BOOT, COSTS, STAGES

FEATURES = {
    "G1": "r29_lmsw_c2_252",
    "G2": "r29_apl_beta60",
    "G3": "r29_pre_salience10",
    "G4": "r29_pre_turnover_cv20",
}
E0 = "R29_E0"
MAIN = {E0: ("base", "base"), **{
    f"R29_{f}_{scope}_ADD": (f if scope != "TEN" else "base", f if scope != "FIVE" else "base")
    for f in FEATURES for scope in ("FIVE", "TEN", "BOTH")
}}
CONTROLS = {
    "G1": ("lmsw_b", "lag20_vol", "lag20_turn"),
    "G2": ("apl_b", "lag20_vol", "lag_log_float_cap"),
    "G3": ("lag10_return", "lag10_max_return", "lag20_vol"),
    "G4": ("lag20_turn", "lag20_vol", "lag_log_float_cap"),
}
CONFIG = {
    "formulas": {
        "G1": {"response_sessions": 252, "pair_minimum": 200, "z_add": .00000255,
               "z_previous_sessions": 200, "z_previous_valid_min": 160,
               "model": "r[u] ~ intercept + r[u-1] + (v[u-1]*r[u-1]); c, no clipping"},
        "G2": {"response_sessions": 60, "pair_minimum": 50,
               "model": "r ~ intercept + leave-own-out market return + leave-own-out up/down touch proportion; abs(c)"},
        "G3": {"sessions": 10, "valid_min": 10, "theta": .1, "delta": .7, "rank": "descending average ties",
               "model": "weighted return minus equal weight return"},
        "G4": {"sessions": 20, "valid_min": 15, "ddof": 1, "model": "std(raw share turnover) / positive mean"},
    },
    "last_observation": "D-1, windows fixed on exchange sessions",
    "historical_data": "Round28 archive raw/corporate actions/adjustment and announcement-aligned FLOAT_SHARES",
    "tolerance": {"limit_CNY": .00500001, "adjustment_relative": .003, "standardized_OLS_condition_max": 1e8},
    "market": "point-in-time XSHG/XSHE ordinary A, listed for 60 exchange sessions, non-ST, tradable normal limit; include delisted",
    "min_market_field_coverage": .95, "controls_min_valid_lag20": 15,
    "directions": {"G1": 1, "G2": -1, "G3": -1, "G4": -1},
    "controls": CONTROLS, "conditions": "rank residuals within day on listed controls and the corresponding E0 OOF score",
    "trigger_replace_abs_rho": .60, "stages": STAGES, "fees": COSTS, "statistics": BOOT,
    "train": "original heads and exact 3 prior years, matured labels only, XGB native added NaN",
    "main": MAIN, "CURRENT_BASELINE_CHANGED": False, "PRODUCTION_CONFIG_CHANGED": False, "AUTO_PROMOTE": False,
}
