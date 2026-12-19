import json

import numpy as np
import pandas as pd
import pytest

from .native import CUT, KEYS, PREFIX
from .run import seal, transform, trial_register
from .screen import daily_cor, external, paired_hits, sha


def key(days):
    return pd.MultiIndex.from_product([pd.to_datetime(days), list("abcdef")], names=KEYS)


def test_fixed_slots_exclude_missing_and_outcome_ties():
    idx = key(["2021-04-01"])
    ranks = pd.Series(range(1, 7), index=idx)
    scores = pd.DataFrame({"a": [np.nan, 2, 1, 1, 5, 100.0]}, index=idx)
    y = pd.Series([10.0, 2, 1, 3, 3, 99], index=idx)
    result = paired_hits(scores, y, ranks)
    assert len(result) == 9
    assert result.a.count() == 5
    assert result.loc[(idx[0][0], 2, 3), "a"] == 1
    assert result.loc[(idx[0][0], 3, 4), "a"] == 0.5
    assert result.index.get_level_values("j").max() == 5


def test_pairwise_reranking_precedes_day_average():
    idx = key(["2021-04-01", "2021-04-02"])
    x = pd.DataFrame({"a": [1, np.nan, 2, 3, 4, 5] * 2}, index=idx)
    y = pd.Series([1, 3, 2, 3, np.nan, 4, 4, 1, 3, 2, np.nan, 1], index=idx)
    np.testing.assert_array_equal(daily_cor(x, y).a, [1, -1])


def test_controls_observe_missing_and_prefix():
    index = key([PREFIX, CUT])
    x = pd.DataFrame({"foo": [1.0, np.nan, 5, 2, 8, 0] * 2}, index=index)
    a = transform(x, "SHUFFLE")
    assert a.isna().equals(x.isna()) and not x.equals(a)
    for k, d in x.groupby(level=0):
        np.testing.assert_equal(np.sort(d.foo), np.sort(a.loc[k].foo))
    b = transform(x, "FUTURE")
    assert b.loc[PREFIX].equals(x.loc[PREFIX]) and not x.loc[CUT].equals(b.loc[CUT])
    assert transform(x, "ALLNAN").isna().all().all()


def test_sealed_three_column_import(tmp_path):
    root = tmp_path / "sealed"
    root.mkdir()
    path = root / "abcd1234abcd1234.parquet"
    pd.DataFrame(
        {
            "date": pd.to_datetime(["2018-01-02", str(PREFIX.date()), str(CUT.date())]),
            "instrument_id": ["x"] * 3,
            "value": [1.0, np.nan, 10.0],
        }
    ).to_parquet(path, index=False)
    path.chmod(0o444)
    manifest = root / "manifest.json"
    item = {"id": path.stem, "file": path.name, "rows": 3, "valid": 2, "sha256": sha(path)}
    manifest.write_text(
        json.dumps(
            {
                "files": [item],
                "train_end": "2021-12-31",
                "validation_end": "2023-12-31",
                "first": "2018-01-02",
                "last": "2026-07-24",
                "slots": 1,
                "transport_attempts": 10,
                "candidate_attempts": 1,
            }
        )
    )
    manifest.chmod(0o444)
    with pytest.raises(ValueError):
        external(root, PREFIX)
    root.chmod(0o500)
    try:
        assert len(external(root, PREFIX)[0]) == 2
        assert len(external(root, CUT)[0]) == 3
        path.chmod(0o600)
        path.write_bytes(b"bad")
        path.chmod(0o444)
        with pytest.raises(ValueError, match="hash"):
            external(root, PREFIX)
    finally:
        root.chmod(0o700)


def test_frozen_and_rejected_candidates_still_count(tmp_path):
    seal(tmp_path / "lock", b"v1")
    with pytest.raises(ValueError):
        seal(tmp_path / "lock", b"v2")
    registry = trial_register(
        pd.DataFrame({"pool": ["A", "B"], "gate": ["PASS", "YEARS"], "factor": ["a", "b"]}),
        {"transport_attempts": 20, "candidate_attempts": 8},
    )
    assert len(registry) == 20 + 8 + 1 + 2 + 8 + 12
    assert registry.primary_account.sum() == 5 and registry.trial.is_unique


def test_postfit_flips_do_not_replace_missing_third():
    from .boundary import measure, ranks

    x = pd.DataFrame(
        {
            "signal_date": pd.Timestamp("2022-06-01"),
            "instrument_id": list("abcd"),
            "score": [4, 3, 2, 1],
        }
    )
    base = ranks(x)
    changed = ranks(x.assign(score=[4, 2, 3, 1]))
    gain = pd.Series([0.2, 0.0, 0.1, 0.3], index=base.index)
    diag = measure(base, changed, gain)
    assert diag["improvements"] == 1 and diag["different_top2_set"] == 1
    assert diag["first_changed"] == 0
    gain.iloc[2] = np.nan
    assert measure(base, changed, gain)["valid_pairs"] == 0


def test_paired_concentration_is_not_a_resimulated_path():
    from .boundary import concentration

    a = pd.Series([0.02, -0.1, 0.09, 0.2], index=pd.date_range("2021-12-29", periods=4))
    output = concentration(a, a * 0)
    assert output["excluding_top3_days"] == pytest.approx(np.log(0.9))
    assert output["strongest_year"] == 2022
