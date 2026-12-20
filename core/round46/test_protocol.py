"""Design, null invariants and candidate scoring tests with synthetic data."""

import numpy as np
import pandas as pd
import pytest

from core.round44.native import REF
from core.round46 import protocol as p
from core.round46 import signals as s


def test_registry_covers_all_cash_accounts():
    design = p.registry()
    assert len(design) == 417 and design.tested.sum() == 204
    assert list(design.loc[design.role.eq("candidate"), "code"]) == p.NAMES
    assert len(set(p.SEEDS)) == 50
    tasks = set(p.tasks())
    assert len(tasks) == len(list(p.tasks())) == 904
    assert set.union(*(set(p.tasks(g)) for g in p.GROUPS)) == tasks
    assert all(
        ("stage1", "S0", code) in tasks and ("stage2", "S0", code) in tasks
        for code in design.code
    )
    for code in [REF, *p.NAMES]:
        assert len([t for t in tasks if t[-1] == code]) == 16


def test_joined_shuffle_preserves_pairs_missing_mask_and_dates():
    ix = pd.MultiIndex.from_product([pd.date_range("2021-03-01", periods=3), list("abcdef")])
    a = pd.DataFrame({"x": np.arange(len(ix), dtype=float)}, index=ix)
    a["z"] = a.x**2
    a.iloc[[0, 7, 14], 1] = np.nan
    b = s.shuffle_vectors(a, 46005)
    pd.testing.assert_frame_equal(b, s.shuffle_vectors(a, 46005))
    assert not b.equals(a)
    pd.testing.assert_frame_equal(a.isna(), b.isna())
    for d in a.index.levels[0]:
        np.testing.assert_array_equal(a.loc[d].to_numpy(), b.loc[d].sort_values("x").to_numpy())


def test_external_rejects_writable_or_substituted_manifest(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text("{}")
    with pytest.raises(ValueError):
        p.external(tmp_path)
    path.chmod(0o444)
    tmp_path.chmod(0o500)
    try:
        with pytest.raises(ValueError):
            p.external(tmp_path)
    finally:
        tmp_path.chmod(0o700)


@pytest.mark.parametrize(("code", "weight"), list(zip(p.HF, [0.03, 0.05], strict=True)))
def test_hf_blends_only_eligible_rows_and_preserves_empty(code, weight):
    def frame(v):
        return pd.DataFrame(
            {
                "signal_date": pd.Timestamp("2025-02-10"),
                "instrument_id": list("abcd")[: len(v)],
                "score": v,
            }
        )

    alpha = frame([0.9, 0.55, 0.6])
    frozen = {"ten": frame([9, 1, 1, 12]), "five": frame([1, 2, 3, 1])}
    scores = s.eligible(alpha, frame([1, 2, 3, 7]))
    z = s.blend(alpha, frozen, scores, code)
    np.testing.assert_allclose(
        z.sort_values("instrument_id").score,
        (0.9 - weight) * np.array([1.0, 0.5, 0.5])
        + (0.1 + weight) * np.array([1 / 3, 2 / 3, 1]),
        atol=1e-15,
        rtol=0,
    )
    pd.testing.assert_frame_equal(
        s.blend(alpha, frozen, scores * np.nan, code), alpha, check_exact=True
    )


def test_equal_sum_before_any_rescale(monkeypatch):
    raw = pd.DataFrame({p.OPEN: [-0.1, 0.3], p.HHI: [0.6, 0.9]})

    def stub(head, frame, end):
        return frame, []

    monkeypatch.setattr(s.screen, "fold", stub)
    np.testing.assert_allclose(s.correction(None, raw, p.PAIR), [0.25, 0.60])
