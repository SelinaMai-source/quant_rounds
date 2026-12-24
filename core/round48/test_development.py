import numpy as np
import pandas as pd
import pytest
from .account import rotated
from .features import compute
from .screen import eligible, choices, compare, aggregate
from .contract import permitted, END, KEYS
from .extract import read, external


def test_limit_process():
    h = np.full((1, 240), 105.0)
    h[:, 30:] = 110.0
    c = h.copy()
    c[:, 31:35] = 108.0
    a = np.ones_like(c)
    l = c.copy()
    l[:, 32] = 107.0
    t = compute(h, l, c, a, a, np.array([110.0]), np.array([100.0])).iloc[0]
    assert t.reseal_max_dd == pytest.approx(3 / 110)
    assert t.open_duration_ratio == pytest.approx(4 / 209)
    assert t.reseal_vol_eff == pytest.approx(4 / 30)
    assert t.ignite_speed == 30
    assert t.pre_seal_vol_surge == 1
    assert t.seal_vol_decay == pytest.approx(30 / 26)


def test_pit_and_zero_denominators():
    x = np.full((1, 240), 110.0)
    z = np.zeros_like(x)
    t = compute(x, x, x, z, z, np.array([110.0]), np.array([100.0])).iloc[0]
    assert (
        np.isnan(t.reseal_vol_eff)
        and np.isnan(t.pre_seal_vol_surge)
        and np.isnan(t.seal_vol_decay)
    )
    assert t.open_duration_ratio == 0 and t.ignite_speed == 0


def test_non_event():
    x = np.full((1, 240), 101.0)
    assert compute(x, x, x, x, x, np.array([110.0]), np.array([100.0])).isna().all().all()


def test_cutoff_and_filtered_projection(tmp_path):
    p = tmp_path / "raw.parquet"
    pd.DataFrame({"x": [END, END + pd.Timedelta(days=5)], "z": [1, 9]}).to_parquet(p)
    assert read(p, "x", ["x", "z"], END, END).z.tolist() == [1]
    with pytest.raises(ValueError):
        read(p, "x", None, END, pd.Timestamp("2024-01-01"))
    with pytest.raises(ValueError):
        external(tmp_path)


def test_pair_ties():
    idx = pd.MultiIndex.from_product([[1, 2, 3], ["a", "b"]], names=KEYS)
    data = pd.DataFrame(dict(x=[0.2, 0.2, 1, 0, 0, 1], y=[2, 1, 2, 1, 2, 2]), index=idx)
    pair = pd.Series([2, 3] * 3, index=idx, name="pos")
    assert compare(data, pair) == (2, 0.75)


def test_sign_and_strict_screens():
    r = dict(max_corr=0.59, positive_years=4, boundary=0.5101, residual_ic=0.001)
    assert eligible(r)
    for k, v in dict(max_corr=0.60, positive_years=3, boundary=0.51, residual_ic=0).items():
        assert not eligible(r | {k: v})


def test_no_backfill_or_redundant_composite():
    r = choices(
        [
            dict(
                name="X",
                source="own",
                positive_years=6,
                residual_ic=0.01,
                boundary=0.52,
                **{"pass": True},
            )
        ]
    )
    assert [x["status"] for x in r] == ["REGISTERED"] * 2 + ["BLOCKED"] * 2
    assert all(p["status"] == "BLOCKED" for p in choices([]))


def test_shuffle():
    ix = pd.MultiIndex.from_product([[11, 12], list("abcd")], names=KEYS)
    v = pd.Series([1, 2, 3, np.nan, 10, 20, 30, 40], index=ix)
    z = rotated(v, 48001)
    pd.testing.assert_series_equal(rotated(v, 48001), z)
    assert not z.equals(v) and z.isna().equals(v.isna())
    for k in [11, 12]:
        assert sorted(z[k].dropna()) == sorted(v[k].dropna())
    block = pd.DataFrame(dict(a=v, b=-v))
    assert np.isnan(aggregate(block, ["a", "b"]).iloc[3])


def test_admission_intersection():
    r = dict(sharpe=1.32, wins_year=4, rank=5, max_dd=0.18)
    base = dict(sharpe=1.2868, max_dd=0.18)
    assert all(permitted(r, base).values())
    for k, v in dict(sharpe=1.30, wins_year=3, rank=6, max_dd=0.181).items():
        assert not all(permitted(r | {k: v}, base).values())
