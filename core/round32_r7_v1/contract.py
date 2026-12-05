"""Frozen Round32 family and required data-specific controls."""
from pathlib import Path

from core.round30_r7_v1.contract import (
    ALPHA, AUCTION_THRESHOLD, BASELINE_STRATEGY_ID, BOOT, COSTS, FROZEN_GATES,
    S0, SEEDS, STAGES, STYLE_THRESHOLD, digest,
)
from core.round31_r7_v1.contract import E0 as PRIOR_E0

REPO = Path(__file__).resolve().parents[2]
BASE = "b3b4a0db5a7712074c7ce0ed723c5b3b6a886af3"
BRANCH = "round32_r7_v1"
E0 = "R32_E0_R7V1"
FIELDS = {"P1":"r32_cb_residual60","P2":"r32_announced_unlock_adv5","P3":"r32_price_delay120","NOISE":"r32_noise"}
STATES = {"P1": ["eligible_bond","bond_data_known","enough_bond_history","residual_available"],
          "P2": ["unlock_coverage","known_nearby_unlock"], "P3": ["delay_available"], "NOISE": []}
FORMAL = {"R32_CB_RESIDUAL_TEN_ADD":"P1", "R32_UNLOCK_PRESSURE_TEN_ADD":"P2", "R32_PRICE_DELAY_TEN_ADD":"P3"}
CONTROLS = dict(zip(FORMAL,("R32_CB_STATE_CONTROL","R32_UNLOCK_STATE_CONTROL","R32_DELAY_STATE_CONTROL"),strict=True))
NOISE = "R32_NOISE_TEN_ADD"
MATRIX = {E0:("E0","native"), **{k:(v,"numeric") for k,v in FORMAL.items()},
          **{CONTROLS[k]:(v,"state") for k,v in FORMAL.items()}, NOISE:("NOISE","numeric")}
RULES = {
    "P1": "Ordinary same-issuer CB including historical redemption/delist, no EB. Highest causal D-20..D-1 average traded CNY amount with >=15 days, code ascending ties. D-60..D-1 OLS with intercept, stock and ex-issuer median bond simple returns; >=40 joint valid, >=20 market bonds, observed trading, verified coupons/preclose. D residual standardized by past SSE/(n-3), clip [-3,3]; NaN for missing quotes, weak sigma (<=1e-10), rank loss or condition number >1e8.",
    "P2": "Date-only notices effective at 09:15 Shanghai the next exchange session; exact timestamps use actual proven availability at or before D+1 09:15. Latest then-effective event version only; dedup stable event key and check aggregate vs shareholder detail. Known D+1..D+5 shares divided by mean actual D-20..D-1 traded shares (>=15 days), log1p. Confirmed no-event can be zero; uncertain feed, revisions or share units remain NaN. Exclude cash dividend conversion; only proven share-base changes.",
    "P3": "Fixed exchange sessions D-120..D-1, lag by full calendar 0..4. Stock simple return verified raw pre-close and adjacent post-adjustment link. Market equal-weight all historical genuinely traded A-share snapshot constituents each day, excluding target contemporaneously and at each lag. Nested OLS with intercept on same >=100 rows; SVD cond <=1e8; unrestricted R2 >=.05; endpoint correction only within 1e-10.",
    "NOISE": "int(sha256('R32_NOISE_V1|YYYY-MM-DD|instrument_id')[:13],16)/16**13",
}
