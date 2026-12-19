"""Synthetic fixtures for a daily short-index overlay."""

import json
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from core.round43 import hedge as h


def _books():
    d = pd.bdate_range("2022-12-28", periods=5)
    q = pd.Series([100, 150, 165, 132, 132], index=d, dtype=float)
    long = pd.DataFrame(
        {
            "trade_date": d,
            "total_asset": [1000, 999, 1049, 947, 946],
            "market_value": [0, 499.5, 524.5, 0, 400],
            "buy_notional": [0, 500, 0, 0, 400],
            "sell_notional": [0, 0, 0, 421, 0],
            "fees": [0, 1, 0, 2, 1],
            "gross_pnl": [0, 0, 50, -100, 0],
        }
    )
    return q, long


def test_lagged_exposure_exact_transfers_and_independent_cashflows():
    price, stock = _books()
    led = h.simulate(price, stock)
    # No exposure over the first 50% index rise. Charge for opening the short.
    v1 = 999 / (1 + 0.5 * h.FEE)
    assert led.hedge_pnl.iloc[1] == led.hedge_carry.iloc[1] == 0
    assert led.hedge_turnover.iloc[1] == pytest.approx(0.5 * v1)
    assert led.total_asset.iloc[1] == pytest.approx(v1)
    # Day two reduces the marked hedge. The fee equation now has the other sign.
    carry = 0.5 * v1 * 0.04 / 252
    q2 = 0.5 * v1 * 1.10
    v2 = (v1 * (1049 / 999 - 0.05) - carry - q2 * h.FEE) / (1 - 0.5 * h.FEE)
    assert led.hedge_carry.iloc[2] == pytest.approx(carry)
    assert led.hedge_turnover.iloc[2] == pytest.approx(q2 - 0.5 * v2)
    assert led.total_asset.iloc[2] == pytest.approx(v2)
    # The long book exits on day three. Its previous hedge still earns the 20% decline.
    assert led.hedge_pnl.iloc[3] == pytest.approx(0.10 * v2)
    assert led.hedge_turnover.iloc[3] == pytest.approx(0.40 * v2)
    assert led.sell_notional.iloc[3] == pytest.approx(421 * v2 / 1049)
    assert led.stock_fees.iloc[3] == pytest.approx(2 * v2 / 1049)
    assert led.stock_gross_pnl.iloc[3] == pytest.approx(-100 * v2 / 1049)
    assert led.hedge_notional.iloc[3] == 0
    # Opening again at the last close pays a fee but there is no hypothetical liquidation.
    assert led.hedge_notional.iloc[-1] == pytest.approx(led.hedge_turnover.iloc[-1])
    assert led.hedge_notional.iloc[-1] > 0
    np.testing.assert_allclose(led.hedge_notional, led.market_value)
    np.testing.assert_allclose(
        led.market_value / led.total_asset, stock.market_value / stock.total_asset
    )
    np.testing.assert_allclose(led.hedge_fees, led.hedge_turnover * 0.0002)
    np.testing.assert_allclose(led.gross_pnl, led.stock_gross_pnl + led.hedge_pnl)
    np.testing.assert_allclose(led.fees, led.stock_fees + led.hedge_carry + led.hedge_fees)
    np.testing.assert_allclose(led.total_asset.diff().fillna(0), led.gross_pnl - led.fees)


def test_later_index_and_stock_changes_preserve_earlier_marks():
    q, stock = _books()
    base = h.simulate(q, stock)
    q.iloc[3:] *= 1.4
    stock.loc[3:, "total_asset"] += 10
    stock.loc[3, "gross_pnl"] += 10
    changed = h.simulate(q, stock)
    pd.testing.assert_frame_equal(changed.iloc[:3], base.iloc[:3], check_exact=True)
    assert not changed.total_asset.iloc[3:].equals(base.total_asset.iloc[3:])


def test_fail_closed_on_bad_price_or_ledger():
    q, stock = _books()
    for bad in [
        q.iloc[1:],
        q.iloc[::-1],
        q.shift(1),
        q * 0,
        q * np.inf,
        q.set_axis(q.index.tz_localize("UTC")),
        q.set_axis(q.index + pd.Timedelta(seconds=1)),
        q.set_axis([q.index[0], *q.index[:-1]]),
    ]:
        with pytest.raises(ValueError):
            h.simulate(bad, stock)
    for field, val in [
        ("market_value", 2000),
        ("fees", -1),
        ("gross_pnl", 3),
        ("total_asset", np.nan),
    ]:
        broken = stock.copy()
        broken.loc[1, field] = val
        with pytest.raises(ValueError):
            h.simulate(q, broken)
    q.iloc[2] *= 10
    with pytest.raises(ValueError, match="Nonpositive"):
        h.simulate(q, stock)


def _save_inputs(root, stock, trades, scenario):
    folder = root / h.LONG / scenario
    folder.mkdir(parents=True)
    stock.to_parquet(folder / "nav.parquet", index=False)
    trades.to_parquet(folder / "trades.parquet", index=False)


def test_run_keeps_exits_reports_costs_and_audits_real_cash_input(tmp_path):
    root = tmp_path / "private" / "accounts"
    q, stock = _books()
    trades = pd.DataFrame({"actual_exit_date": [q.index[3]], "ret": [-0.12]})
    cash = stock.copy()
    cash[list(h.INPUT)] = 0.0
    cash["total_asset"] = 1000.0
    _save_inputs(root, stock, trades, "S0")
    future = stock.copy()
    future.loc[4, "market_value"] = 250.0
    _save_inputs(root, future, trades, "FUTURE")
    _save_inputs(root, cash, trades.iloc[:0], "ALLNAN")
    report = h.run(q, tmp_path, ("S0", "FUTURE", "ALLNAN"))
    json.dumps(report, allow_nan=False)
    assert report["future"]["identical_nav_days"] == 3
    no_signal = report["scenarios"]["ALLNAN"]
    assert no_signal["fees"] == no_signal["gross_pnl"] == no_signal["net_pnl"] == 0
    assert no_signal["completed_trades"] == 0
    obs = report["scenarios"]["S0"]
    folder = root / h.CODE / "S0"
    assert obs["completed_trades"] == 1
    pd.testing.assert_frame_equal(trades, pd.read_parquet(folder / "trades.parquet"))
    nav = pd.read_parquet(folder / "nav.parquet")
    assert obs["nav_sha256"] == sha256((folder / "nav.parquet").read_bytes()).hexdigest()
    assert obs["fees"] == pytest.approx(
        obs["stock_fees"] + obs["hedge_fees"] + obs["hedge_carry"]
    )
    assert obs["net_pnl"] == pytest.approx(obs["final_asset"] - obs["initial_asset"])
    expected = (
        (stock.buy_notional + stock.sell_notional) / (2 * stock.total_asset.shift(1))
    ).mean() * 252
    assert obs["annualized_turnover"] == pytest.approx(expected)
    assert obs["annualized_hedge_turnover"] == pytest.approx(
        (nav.hedge_turnover / nav.total_asset.shift(1)).mean() * 252
    )
    with pytest.raises(ValueError, match="scenario"):
        h.run(q, tmp_path, ("S0", "S0"))
    stock.to_parquet(root / h.LONG / "ALLNAN" / "nav.parquet", index=False)
    with pytest.raises(ValueError, match="Cash control"):
        h.run(q, tmp_path, ("ALLNAN",))
