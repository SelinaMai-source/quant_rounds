"""Frozen Round31 R7 variants and round-specific controls."""
from core.round30_r7_v1.contract import (ALPHA, AUCTION_THRESHOLD, BASELINE_STRATEGY_ID, BOOT, COSTS,
    HEADS, REPO, S0, SEEDS, STAGES, STYLE_THRESHOLD, FROZEN_GATES, digest)
from core.round30_r7_v1.contract import E0 as PRIOR_E0

BASE = "701f7b9d4aa4937dad692c5cedd1ef290a847316"
BRANCH = "round31_r7_v1"
E0 = "R31_E0_R7V1"
NO_RISK = "R31_DIAG_E0_NO_CLEAN_RISK"
FEATURES = {"P1":"r31_sue_event20","P2":"r31_fip_signed60","P3":"r31_vr_leadlag_prelimit",
            "RET60":"r31_ret60","NOISE":"r31_noise"}
METHODS = ("FIVE_ADD","SCORE05")
VARIANTS = {f"R31_{factor}_{method}":(factor,method) for factor in FEATURES for method in METHODS}
FORMAL = {x:y for x,y in VARIANTS.items() if y[0] in ("P1","P2","P3")}
MATRIX = {E0:("E0","NATIVE"),**VARIANTS}
NEAR = {"P1":["report_age"],"P2":["r31_ret60","g1_ret_5"],
        "P3":["first_touch_minute","valid_pairs","g_prim_px_vol_corr"]}
RULES = {
 "P1":"Net profit attributable to parent, contemporaneous CNY consolidated cumulative disclosures converted to quarters; 8 preceding seasonal deltas (through q-12) and ddof=1; frozen at first official report; available on next exchange session; linear age<20; zeros only from reconciled announcement coverage",
 "P2":"D-61 and D-1 valid adjusted closes; exact exchange sessions; D-60..D-1 minimum 50 valid genuine adjacent returns. log(C[-1]/C[-61]); abs(R60)*(p_pos-p_neg). True traded zeros in denominator. RET60 shares exact mask",
 "P3":"Official tick-rounded legal D limit, first touching minute; signed Corr(V_t,r_t+1)-Corr(r_t,V_t+1), exact common genuine neighboring pairs fully prior to touch with t-1 quote; no midday/overnight/missing joins; >=30 valid pairs and both variances nonzero",
 "NOISE":"int(sha256('R31_NOISE_V1|YYYY-MM-DD|instrument_id')[:13],16)/16**13"
}
