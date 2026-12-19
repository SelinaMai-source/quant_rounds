"""Pure scoring and registration invariants. No access to the private panels."""

import numpy as np
import pandas as pd
import pytest

from core.round45 import protocol as p
from core.round45 import signals as s


def frame(values):
    return pd.DataFrame(
        {
            "signal_date": pd.Timestamp("2025-01-02"),
            "instrument_id": list("abcdef")[: len(values)],
            "score": values,
        }
    )


def test_ties_never_cross_strict_order():
    a, b = frame([4, 3, 3, 3, 1]), frame([1, 4, 4, 6, 7])
    r = s.tied(a, b)
    np.testing.assert_array_equal(r.score, [5, 2.5, 2.5, 4, 1])
    assert list(s.ordinal(a, b).instrument_id) == list("adbce")
    assert list(s.ordinal(a, a).instrument_id) == list("abcde")


def test_daily_permutation_including_missing_keys():
    z = (
        pd.concat(
            [
                frame([1.0, 2.0, 3.0, np.nan]),
                frame([10.0, 20.0, 30.0, 40.0]).assign(signal_date=pd.Timestamp("2025-01-03")),
            ]
        )
        .set_index(s.SIG)
        .score
    )
    q = s.permute(z, 44191)
    pd.testing.assert_series_equal(q, s.permute(z, 44191))
    assert not q.equals(z)
    pd.testing.assert_series_equal(q.isna(), z.isna())
    for day in z.index.levels[0]:
        np.testing.assert_array_equal(np.sort(q.loc[day]), np.sort(z.loc[day]))


@pytest.mark.parametrize(("code", "wt"), list(p.WEIGHTS.items()))
def test_fixed_blend_ranks_eligible_scores_only(code, wt):
    base = {"ten": frame([2.0, 1.0, 1.0, 5.0]), "five": frame([1.0, 2.0, 3.0, 1.0])}
    alpha = frame([0.9, 0.6, 0.7])
    scores = s.eligible(alpha, frame([5.0, 1.0, 1.0, 0.0]))
    result = s.blend(alpha, base, scores, code).sort_values("instrument_id")
    expected = (
        (0.9 - wt) * np.array([1.0, 0.5, 0.5])
        + 0.10 * np.array([1 / 3, 2 / 3, 1])
        + wt * np.array([1.0, 0.5, 0.5])
    )
    np.testing.assert_allclose(result.score, expected, atol=1e-15, rtol=0)
    pd.testing.assert_frame_equal(
        alpha, s.blend(alpha, base, scores * np.nan, code), check_exact=True
    )
    scores.iloc[1] = np.nan
    with pytest.raises(ValueError, match="Partial"):
        s.blend(alpha, base, scores, code)


def test_full_registration_and_seal(tmp_path):
    reg = p.registry()
    assert len(set(p.RS + p.HS)) == 60 and p.RS[0] == 44191
    assert reg.code.is_unique and (reg.schedule == "full").sum() == 74
    assert len(set(p.tasks())) == len(list(p.tasks())) == 1724
    assert set(reg.code) == {z[2] for z in p.tasks()}
    assert reg.loc[reg.role.eq("candidate"), "code"].tolist() == list(p.WEIGHTS)
    file = tmp_path / "example"
    p.seal(file, b"one")
    with pytest.raises(ValueError, match="Registration changed"):
        p.seal(file, b"two")
    assert file.read_bytes() == b"one"
