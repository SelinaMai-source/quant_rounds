"""Corrected Round30 branch contract."""
from core.round7.contract import CANDIDATE_CODE, GAP_FLOOR, SEEDS, TEN_WEIGHT, model_parameters
from core.round28.contract import BOOT, BRIDGE, HEADS, REPO, STAGES, digest
from core.round30.contract import FROZEN_GATES, MIGRATED, NEW, NOISE_COLUMN

BASE = "4fc49db8ed91174a3322bc2e54b3922624b73ae6"
BRANCH = "round30_r7_v1"
BASELINE_STRATEGY_ID = CANDIDATE_CODE
E0 = "R30R_E0_R7V1"
STYLE_THRESHOLD = 0.32333333333333336
AUCTION_THRESHOLD = 0.5993333333333334
ORIGINAL_HASH = "5313ddea618ad66da5d622e1820153a6adf50e9568be962bc460ca979cdf88bf"
ALIASES = {"baseline_v1":BASELINE_STRATEGY_ID,"baseline_v2":"R4_E_top1_minus_median","baseline_v3":"R8_E02",
           "baseline_v4":"R9_B03","baseline_v5":"R16_O01","r7_v1":BASELINE_STRATEGY_ID}
FEATURES = {**MIGRATED,**dict(zip(("N1","N2","N3"),NEW.values(),strict=True))}
SCOPES = ("FIVE","TEN","BOTH")
ECONOMIC = {f"R30R_{factor}_{scope}_ADD": (factor if scope!="TEN" else "base",factor if scope!="FIVE" else "base")
            for factor in FEATURES for scope in SCOPES}
NOISES = {f"R30R_NOISE_{scope}": ("NOISE" if scope!="TEN" else "base","NOISE" if scope!="FIVE" else "base") for scope in SCOPES}
MATRIX = {E0:("base","base"),**ECONOMIC,**NOISES}
VARIANTS = {"base":None,**FEATURES,"NOISE":NOISE_COLUMN}
S0 = "S0_R7_ORIGINAL"
COSTS = {S0:{}, "S1_BUY_PLUS_10BP":{"buy_extra_slippage_bps":10},
         "S2_BUY_PLUS_20BP":{"buy_extra_slippage_bps":20}, "S3_HISTORICAL_STAMP_TAX":{"historical_stamp_tax":True}}
ATTRIBUTION_CONTROL = {"pre_gap":["e0_five","e0_ten"],"eligible_gap":["e0_fused"]}
ALPHA = .05
