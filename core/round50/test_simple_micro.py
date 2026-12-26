"""Synthetic checks for minute alignment, observation clocks and factor definitions."""

import numpy as np
import pandas as pd
import pytest

if __package__:
    from .simple_micro import SESSION, SLOTS, align, compute, load_keys
else:
    from simple_micro import SESSION, SLOTS, align, compute, load_keys


def panel(n=1):
    price = np.full((n, 240), 10.0)
    return [
        price.copy(),
        price.copy(),
        price.copy(),
        price.copy(),
        np.ones_like(price),
        np.ones_like(price),
        np.full(n, 10.0),
    ]


def test_touch_precedes_seal_and_touch_low_ambiguous():
    op, h, low, c, v, a, cap = panel(2)
    h[:, :20] = low[:, :20] = c[:, :20] = 9.0
    c[:, 20:35] = low[:, 20:35] = 9.8
    c[0, 20] = 9.5
    low[:, 20] = 8.0  # may have preceded the first touch
    low[1, 25] = 9.4
    low[:, 43] = 9.9
    out = compute(op, h, low, c, v, a, cap)
    np.testing.assert_allclose(out.reseal_max_dd, [0.05, 0.06])
    assert out.touch_precedes_seal.sum() == out.deeper_than_post_seal.sum() == 2


def test_touch_without_close_and_last_slot_censoring():
    op, h, low, c, v, a, cap = panel(3)
    h[:, :] = low[:, :] = c[:, :] = 9.7
    h[0, 20] = h[1, -1] = 10.0
    out = compute(op, h, low, c, v, a, cap)
    assert out.reseal_max_dd.iloc[0] == pytest.approx(0.03)
    assert out.reseal_max_dd.iloc[1:].isna().all()
    assert out.seal_vol_decay.isna().all()


def test_only_sealed_volume_and_session_windows():
    op, h, low, c, v, a, cap = panel(3)
    h[:, :20] = low[:, :20] = c[:, :20] = 9.8
    h[:, 15] = 10.0
    v[:, 20] = v[:, 51] = 1000  # first seal and slot +31 excluded
    v[:, 210:] = 2
    c[:, 25] = low[:, 25] = c[:, 210] = low[:, 210] = 9.7
    v[:, 25] = v[:, 210] = 1000  # unsealed
    v[1, 21:51] = 0
    v[2, 210:] = 0
    out = compute(op, h, low, c, v, a, cap)
    assert out.seal_vol_decay.iloc[0] == pytest.approx(2.0)
    assert np.isnan(out.seal_vol_decay.iloc[1])
    assert out.seal_vol_decay.iloc[2] == 0.0


def test_up_down_uses_amount_not_volume_and_ignores_flat_bars():
    op, h, low, c, v, a, cap = panel(3)
    op[:2, 0] = low[:2, 0] = 9.9
    c[0, 1] = low[0, 1] = 9.8
    a[0, :4] = [3, 2, 5, 9000]
    v[0, :4] = [100, 2, 40, 9000]
    cap[0] = np.nan  # independent of upper limit
    out = compute(op, h, low, c, v, a, cap)
    assert out.up_down_min_vol_ratio.iloc[0] == pytest.approx(np.log(4.0))
    assert out.up_down_min_vol_ratio.iloc[1:].isna().all()


def test_mixed_year_input_rejected(tmp_path):
    f = tmp_path / "keys.parquet"
    pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2023-12-28", "2024-01-02"]),
            "instrument_id": ["a", "b"],
        }
    ).to_parquet(f)
    with pytest.raises(ValueError, match="Development-only"):
        load_keys(f)


def test_incomplete_duplicate_and_late_minutes_rejected():
    day = pd.Timestamp("2021-06-18")
    start = day.tz_localize(SESSION)
    keys = pd.DataFrame({"trade_date": day, "instrument_id": list("abcd"), "limit_up": 10.0})
    frames = []
    for code in keys.instrument_id:
        slots = SLOTS.copy()
        if code == "b":
            slots[1] = slots[0]
        if code == "c":
            slots = slots[:-1]
        time = start + pd.to_timedelta(slots, unit="m")
        x = pd.DataFrame(
            {
                "trade_date": day,
                "bar_time": time,
                "instrument_id": code,
                "event_available_at": time + pd.Timedelta(minutes=1),
                "open": 10.0,
                "high": 10.0,
                "low": 10.0,
                "close": 10.0,
                "amount": 20.0,
                "volume": 2.0,
            }
        )
        if code == "d":
            x.loc[0, "event_available_at"] = start + pd.Timedelta(hours=15, seconds=1)
        frames.append(x)
    out = align(pd.concat(frames, ignore_index=True), keys)
    assert out.instrument_id.tolist() == ["a"]
    assert out.seal_vol_decay.iloc[0] == 1.0
