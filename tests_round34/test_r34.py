from pathlib import Path
from types import SimpleNamespace
import sys

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
PROJECT = REPO.parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO), str(PROJECT / "CoAlpha/src")]

from core.round34_r7_v1.research import apply_timing, comparison_sample, shortlisted_similarity
from core.round34_r7_v1.baseline import require_parity


def test_original_risk_and_frozen_ranking():
    date = pd.date_range("2020-01-01", periods=3)
    alpha = pd.DataFrame({"signal_date": date.repeat(2), "instrument_id": ["A", "B"] * 3,
                          "score": [.8, .5] * 3})
    risk = pd.DataFrame({"signal_date": date, "allocation_multiplier": [0., 1., .5]})
    values = pd.DataFrame({"date": date, "value": [2., 2., 0.]})
    one = apply_timing(alpha, risk, values, {"direction": 1, "threshold": 1, "timing": "T1"})
    two = apply_timing(alpha, risk, values, {"direction": 1, "threshold": 1, "timing": "T2"})
    assert one.signal_date.min() == date[1]
    assert one.allocation_multiplier.to_list() == [.5, .5, .5, .5]
    assert two.allocation_multiplier.to_list() == [.25, .25, 1., 1., .5, .5]
    assert two.score.to_list() == alpha.score.to_list()


def test_real_e0_ledger_parity():
    location = PROJECT / "result/round34_r7_v1"
    if not (location / "audit/e0_parity.json").exists():
        pytest.skip("Requires the server replay")
    proof = require_parity(location)
    assert [list(x.values())[0]["terminal_nav"] for x in proof.values()] == pytest.approx(
        [7761997.913459034, 300057.5270877236])
    assert all(item["ledger_types"] == 10 for stage in proof.values() for item in stage.values())

def test_shortlist_similarity_matches_stock_keys_and_reports_coverage():
    days = pd.date_range("2023-01-01", periods=2)
    first = pd.DataFrame({"date": days.repeat(3), "instrument_id": ["A", "B", "C"] * 2,
                          "value": [1., 2., 3., 4., 5., 6.]})
    second = first.loc[~(first.date.eq(days[1]) & first.instrument_id.eq("A"))].copy()
    second["value"] *= -1
    result, = shortlisted_similarity([{"factor_id": "first"}, {"factor_id": "second"}],
                                      {"first": first, "second": second})
    assert result["shared_rows"] == 5
    assert result["shared_dates"] == 2
    assert result["daily_spearman_dates"] == 1
    assert result["mean_daily_spearman"] == pytest.approx(-1)


def test_shortlist_similarity_keeps_timing_observations_date_level():
    days = pd.date_range("2023-01-01", periods=4)
    first = pd.DataFrame({"date": days, "value": [1., 2., 3., 4.]})
    second = first.assign(value=first.value ** 2)
    samples = {"first": first, "second": second}
    assert shortlisted_similarity([{"factor_id": "first", "timing": "T1"},
                                  {"factor_id": "second", "timing": "T2"}], samples) == []
    result, = shortlisted_similarity([{"factor_id": "first", "timing": "T1"},
                                       {"factor_id": "second", "timing": "T1"}], samples)
    assert result["shared_dates"] == 4
    assert result["pooled_spearman"] == pytest.approx(1)
    assert result["daily_spearman_dates"] == 0

def test_comparison_sample_excludes_late_labels_and_ineligible_days():
    dates = pd.date_range("2023-12-28", periods=3)
    opportunities = pd.DataFrame({"date": dates, "matured_at": pd.to_datetime(
        ["2023-12-30", "2024-01-02", "2023-12-31"]),
        "allocation_multiplier": [1., 1., 0.], "downside": [.1, .2, .3]})
    values = pd.DataFrame({"date": dates, "value": [2., 3., 4.]})
    factor = SimpleNamespace(kind="TIMING_DAY", timing="T1")
    sample = comparison_sample(factor, values, None, opportunities, "2023-12-28", "2023-12-31", -1)
    assert sample.date.to_list() == [dates[0]]
    assert sample.value.to_list() == [-2.]


def test_combination_universe_covers_every_frozen_subset_and_is_order_independent():
    from core.round34_r7_v1.core_combinations import universe

    rules = [{"factor_id": field} for field in "abcd"]
    matrix = universe(rules)
    assert matrix == universe(rules[::-1])
    assert len(matrix) == 15
    assert [len(group) for group in matrix.values()] == [1] * 4 + [2] * 6 + [3] * 4 + [4]


def test_combined_timing_uses_union_without_repeated_size_changes():
    from core.round34_r7_v1.core_combinations import _timing

    date = pd.date_range("2020-01-01", periods=4)
    alpha = pd.DataFrame({"signal_date": date, "instrument_id": ["A"] * 4, "score": [.8] * 4})
    risk = pd.DataFrame({"signal_date": date, "allocation_multiplier": [0., 1., .5, 0.]})
    one = {"direction": 1, "threshold": 1, "timing": "T1"}
    two = one | {"timing": "T2"}
    signals = pd.DataFrame({"date": date, "value": [2., 2., 2., 0.]})
    result = _timing(alpha, risk, [(one, signals), (one, signals), (two, signals), (two, signals)])
    assert result.signal_date.to_list() == date[:3].to_list()
    assert result.allocation_multiplier.to_list() == [.25, .5, .25]


def test_pit_input_scope_and_next_open_are_prefix_stable(tmp_path):
    from core.round34_r7_v1.baseline import E0
    from core.round34_r7_v1.research import CONTROLS_DAY, inputs

    dates = pd.bdate_range("2020-01-01", periods=4)
    data = tmp_path / "data"
    data.mkdir()
    market = pd.DataFrame({"trade_date": dates.repeat(2), "instrument_id": ["A", "B"] * 4,
                           "open": 10., "high": 10., "low": 10., "close": 10.,
                           "volume": 100., "paused": False})
    market.to_parquet(data / "market.parquet", index=False)
    members = pd.DataFrame({"trade_date": dates[[0, 2]], "instrument_id": ["A", "B"]})
    members.to_parquet(data / "ten_candidates.parquet", index=False)
    members.assign(entry_date=dates[[1, 3]], known_gap=[.02, -.03]).to_parquet(
        data / "opening_quotes.parquet", index=False)
    origin = tmp_path / "private/strategies" / E0
    origin.mkdir(parents=True)
    pd.DataFrame({"signal_date": dates, **dict.fromkeys(CONTROLS_DAY, 1.)}).to_parquet(
        origin / "daily_risk.parquet", index=False)
    short, full = (inputs(tmp_path, end)["stock"] for end in (dates[2], dates[-1]))
    pd.testing.assert_frame_equal(short.loc[short.date.lt(dates[2])], full.loc[full.date.lt(dates[2])])
    early_b = full.loc[full.instrument_id.eq("B") & full.date.eq(dates[0])].iloc[0]
    assert not early_b.r7_candidate
    assert pd.isna(short.loc[short.instrument_id.eq("B") & short.date.eq(dates[2]), "d1_open_gap"].iloc[0])
    assert full.loc[full.instrument_id.eq("B") & full.date.eq(dates[2]), "d1_open_gap"].iloc[0] == -.03


def test_ablation_and_combination_matrix_keeps_baseline_inputs_distinct():
    from core.round34_r7_v1.ablation import delay_signals, variants
    from core.round34_r7_v1.accounts import rule_groups

    designs = list(variants())
    assert len(designs) == len({code for _, code, _ in designs}) == 35
    assert all(set(fields) < set(head.features) for head, _, fields in designs)
    rules = [{"factor_id": key * 16} for key in "abcd"]
    assert len(rule_groups(rules)) == 4
    assert len(rule_groups(rules, include_combinations=True)) == 15
    days = pd.bdate_range("2020-01-01", periods=3)
    signals = pd.DataFrame({"signal_date": days, "instrument_id": ["A", "B", "C"], "score": [1., 2., 3.]})
    delayed = delay_signals(signals, days)
    assert delayed.signal_date.tolist() == days[1:].tolist()
    assert delayed.instrument_id.tolist() == ["A", "B"]


def test_factor_archive_sweep_freezes_unique_combinations_per_base(tmp_path):
    from itertools import combinations
    from core.round34_r7_v1.factor_v1_study import BASES, frozen_design

    ids = [f"candidate{i}" for i in range(10)]
    matrix = frozen_design(tmp_path, ids)
    assert matrix == frozen_design(tmp_path, ids[::-1])
    assert len(matrix) == 144
    for base in BASES:
        groups = {tuple(row["factors"]) for row in matrix.values() if row["base"] == base}
        assert len(groups) == 72
        assert set(combinations(sorted(ids), 2)) <= groups


def test_dual_head_archive_routes_the_same_group_into_all_three_placements():
    from core.round34_r7_v1.dual_head_study import _fold_map, build_design

    group = ("factor_one", "factor_two")
    adjustments = {("five", 2025, group): ["d1_open_gap"]}
    design = build_design([group], adjustments)
    assert {(trial["placement"], trial["mode"]) for trial in design.values()} == {
        ("five", "full"), ("ten", "full"), ("both", "full"),
        ("five", "adjusted"), ("both", "adjusted"),
    }
    folds = _fold_map(design, [2024, 2025], {"adjusted": adjustments})
    full = {trial["placement"]: folds[code] for code, trial in design.items() if trial["mode"] == "full"}
    assert full["both"] == full["five"] | full["ten"]
    adjusted = next(folds[code]["five"] for code, trial in design.items()
                    if trial["mode"] == "adjusted" and trial["placement"] == "both")
    assert adjusted[0] == full["five"]["five"][0]
    assert adjusted[1][2] == ("d1_open_gap",)
