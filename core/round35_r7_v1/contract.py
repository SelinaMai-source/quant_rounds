"""Frozen research scope for the two-expert routing experiment."""

from core.round30_r7_v1.contract import S0, STAGES
from core.round34_r7_v1.baseline import E0
from core.round7.contract import FIVE_HEAD, TEN_HEAD

DEVELOPMENT = ('2018-01-01', '2021-12-31')
SELECTION = ('2022-01-01', '2023-12-31')
REVIEW = ('2024-01-01', '2025-12-31')
EXTENSION = ('2026-01-01', '2026-11-30')
PILOT = ('2020-01-01', '2021-12-31')
PARENT = '87815fb8a414a79913d9ee860470470682142f61'
FRAMEWORK = '474ba06406269bce2aa5626497c4e4611a7a5798'
FRAMEWORK_V2 = '0faef9d3c381d89cf982e38fc2ac1d570cd1bd43'
PUBLIC_ARCHIVE = '4d2b617ef0e76e5a053d5a6ef6c0322eceec38fa'
LOCAL_ARCHIVE = '129178fbc586a85f07db7769f44e04dfa2958ea8'
EXPERT_FIELD = 'h4_large_net_to_turnover'
E1 = 'five_drop_' + EXPERT_FIELD
HEADS = (FIVE_HEAD, TEN_HEAD)
FREQUENCIES = ('weekly', 'monthly', 'bimonthly', 'quarterly', 'semiannual')
HORIZON = 20
EDGE_FLOOR = .001
ORACLE_FLOOR = .0005
MIN_FIT = 120
MIN_BUCKET = 20
MIN_COVERAGE = .70
ALPHA = .05
BLOCK = 20
DRAWS = 10000
SEED = 35
INITIAL = 300_000
BUDGET = 120_000
MAX_FORMULAS = 8
MAX_API_ATTEMPTS = 48


def ablations():
    for head in HEADS:
        for field in head.features:
            yield f'{head.name}_drop_{field}', head, field
