"""Round33 branch with the experiment IDs frozen in the user protocol."""
from pathlib import Path

from core.round30_r7_v1.contract import (ALPHA,AUCTION_THRESHOLD,BASELINE_STRATEGY_ID,BOOT,COSTS,
                                        FROZEN_GATES,S0,SEEDS,STAGES,STYLE_THRESHOLD,digest)

REPO = Path(__file__).resolve().parents[2]
BASE = "b3b4a0db5a7712074c7ce0ed723c5b3b6a886af3"
ROUND32_REFERENCE = "73781199085ecca5ed26fccaae4f78f74fda0e98"
BRANCH = "round33_r7_v1"
E0 = "R32_E0_R7V1"
PRIOR_E0 = "R31_E0_R7V1"
N3 = "R30R_N3_FIVE_ADD"
NO_RISK = "R31_DIAG_E0_NO_CLEAN_RISK"
HALF = "R32_DIAG_CONST_HALF"
BINARY = "R32_DIAG_ON_OFF_ONLY"
RESTORE = "R32_DIAG_N3_RESTORE_REJECT_DATES"
RESTORE_DAYS = ("2026-04-08","2026-11-11")
N3_DAYS = ("2026-01-09",*RESTORE_DAYS[:1],"2026-10-08",*RESTORE_DAYS[1:])
FEATURES = {"Q1":"r33_ear2_event20","Q2":"r33_announced_unlock_next5"}
FORMAL = {f"R32_{f}_{m}":(f,m) for f in FEATURES for m in ("FIVE_ADD","SCORE05")}
MAIN_REFS = {N3:"round30_r7_v1","R31_NOISE_FIVE_ADD":"round31_r7_v1","R31_NOISE_SCORE05":"round31_r7_v1"}
MATRIX = {E0:("E0","NATIVE"),**FORMAL,**{x:("ARCHIVE","VERIFIED_REFERENCE") for x in MAIN_REFS}}
DIAGS = {HALF:(.5,"all pre-risk dates"),BINARY:(1.,"original activity mask"),RESTORE:(None,RESTORE_DAYS),
         NO_RISK:(1.,"archive reference")}
RULES = {
    "Q1":"For latest formally released report, first exchange day strictly after date a, next day b. EAR2=prod(1+eligible stock returns)-prod(1+leave-self-out equal-weight historical A-share market returns) on a,b. D-b 1..20 active with no decay and positive direction. Most recent report with incomplete window is PENDING even if prior one was active. Unknown coverage, ambiguous report date, any suspended/missing quote/market return -> NaN. Verified no recent report -> zero. Do not use prior earnings numeric mask.",
    "Q2":"Negative ratio of known batch scheduled share unlock on D+1..D+5 over effective D free float shares. Date-only release enters next exchange day. Apply then-public revisions, cancellation and exchange-effective calendar. Verified totals vs detail only once. True zero only from proven complete coverage; versions or share basis unknown -> NaN; block accounts if source fails audit.",
}
