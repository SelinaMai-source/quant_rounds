"""Matched-notional short index overlay on the existing long sleeve.

Both ledgers retain the same stock exits. The overlay compounds portfolio
returns and has no orders in the stock execution engine.
"""

from __future__ import annotations

import math
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

LONG = "R43_B1_LONG_DROP5"
CODE = "R43_B2_HEDGED_DROP5"
CARRY = 0.04
SESSIONS = 252
FEE = 2 / 10_000
SCENARIOS = ("S0", "S1", "S2", "S3", "S4", "S5", "ALLNAN", "SHUFFLE", "FUTURE")
INPUT = ("total_asset", "market_value", "buy_notional", "sell_notional", "fees", "gross_pnl")
FLOWS = (
    "buy_notional",
    "sell_notional",
    "stock_gross_pnl",
    "stock_fees",
    "hedge_pnl",
    "hedge_carry",
    "hedge_turnover",
    "hedge_fees",
    "gross_pnl",
    "fees",
    "net_pnl",
)


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _dates(index):
    _check(
        isinstance(index, pd.DatetimeIndex)
        and index.tz is None
        and not index.hasnans
        and index.equals(index.normalize())
        and index.is_monotonic_increasing
        and index.is_unique
        and len(index) > 1,
        "Expected distinct increasing daily dates",
    )
    return index.as_unit("ns")


def _inputs(index_close, long_nav):
    _check(isinstance(index_close, pd.Series), "Expected a single closing price series")
    dates = _dates(index_close.index)
    observed = _dates(pd.DatetimeIndex(long_nav["trade_date"]))
    _check(dates.equals(observed), "Index and long calendars must match exactly")
    px = index_close.to_numpy(dtype=float)
    _check(np.isfinite(px).all() and (px > 0).all(), "Invalid index close")
    x = long_nav[list(INPUT)].to_numpy(dtype=float)
    _check(
        np.isfinite(x).all()
        and (x[:, 0] > 0).all()
        and (x[:, 1:5] >= 0).all()
        and (x[:, 1] <= x[:, 0] + 1e-7).all(),
        "Invalid long account",
    )
    _check((x[0, 1:] == 0).all(), "Initial mark must be uninvested")
    _check(
        np.allclose(np.diff(x[:, 0]), x[1:, 5] - x[1:, 4], atol=1e-6, rtol=1e-12),
        "Long daily gross less fees does not reconcile",
    )
    return dates, px, x


def simulate(index_close: pd.Series, long_nav: pd.DataFrame) -> pd.DataFrame:
    """Use yesterday's portfolio weights, then reset the hedge at today's close.

    If P is pre-fee capital, H the old short after index movement, w today's
    closing long weight and c the transfer fee, solve V=P-c*abs(w*V-H).
    Thus the traded notional is abs(w*P-H)/(1+sign(w*P-H)*c*w). The current
    mark changes the next interval's hedge and never the elapsed return.
    """
    dates, px, x = _inputs(index_close, long_nav)
    wealth = np.empty(len(px))
    wealth[0] = x[0, 0]
    short = np.zeros(len(px))
    data = {col: np.zeros(len(px)) for col in FLOWS}
    for i in range(1, len(px)):
        long_nav_i, value, buy, sell, fees, gross = x[i]
        scale = wealth[i - 1] / x[i - 1, 0]
        weight = value / long_nav_i
        move = px[i] / px[i - 1]
        marked = short[i - 1] * move
        hedge_pnl = -short[i - 1] * (move - 1)
        carry = short[i - 1] * (CARRY / SESSIONS)
        pre_fee = wealth[i - 1] + (gross - fees) * scale + hedge_pnl - carry
        gap = weight * pre_fee - marked
        traded = abs(gap) / (1 + math.copysign(FEE * weight, gap))
        charge = traded * FEE
        wealth[i] = pre_fee - charge
        _check(math.isfinite(wealth[i]) and wealth[i] > 0, "Nonpositive hedged NAV")
        short[i] = weight * wealth[i]
        _check(
            math.isclose(traded, abs(short[i] - marked), rel_tol=1e-12, abs_tol=1e-7),
            "Unreconciled hedge transfer",
        )
        data["buy_notional"][i] = scale * buy
        data["sell_notional"][i] = scale * sell
        data["stock_gross_pnl"][i] = scale * gross
        data["stock_fees"][i] = scale * fees
        data["hedge_pnl"][i] = hedge_pnl
        data["hedge_carry"][i] = carry
        data["hedge_turnover"][i] = traded
        data["hedge_fees"][i] = charge

    data["gross_pnl"] = data["stock_gross_pnl"] + data["hedge_pnl"]
    data["fees"] = data["stock_fees"] + data["hedge_carry"] + data["hedge_fees"]
    data["net_pnl"] = data["gross_pnl"] - data["fees"]
    # Reconcile to the return formula independently of the gross/fees ledger.
    check_wealth = (
        wealth[:-1]
        * (
            x[1:, 0] / x[:-1, 0]
            - x[:-1, 1] / x[:-1, 0] * (px[1:] / px[:-1] - 1 + CARRY / SESSIONS)
        )
        - data["hedge_fees"][1:]
    )
    _check(
        np.allclose(wealth[1:], check_wealth, atol=1e-5, rtol=1e-10)
        and np.allclose(wealth, wealth[0] + np.cumsum(data["net_pnl"]), atol=1e-6, rtol=1e-11),
        "Hedged NAV reconciliation failed",
    )
    return pd.DataFrame(
        {
            "trade_date": dates,
            "total_asset": wealth,
            "market_value": short,
            "hedge_notional": short,
            **data,
        }
    )


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _audit(nav, trades):
    errors = nav.total_asset.diff().iloc[1:] - nav.net_pnl.iloc[1:]
    prior = nav.total_asset.shift(1)
    stock_turnover = (nav.buy_notional + nav.sell_notional) / (2 * prior)
    hedge_turnover = nav.hedge_turnover / prior
    return {
        "nav_days": len(nav),
        "completed_trades": len(trades),
        "first_date": str(nav.trade_date.iloc[0].date()),
        "last_date": str(nav.trade_date.iloc[-1].date()),
        "initial_asset": float(nav.total_asset.iloc[0]),
        "final_asset": float(nav.total_asset.iloc[-1]),
        "terminal_market_value": float(nav.market_value.iloc[-1]),
        "terminal_hedge_notional": float(nav.hedge_notional.iloc[-1]),
        "accounting_max_abs_error": float(errors.abs().max()),
        "annualized_turnover": float(SESSIONS * stock_turnover.iloc[1:].mean()),
        "annualized_hedge_turnover": float(SESSIONS * hedge_turnover.iloc[1:].mean()),
        **{k: math.fsum(nav[k]) for k in FLOWS},
    }


def run(index_close: pd.Series, out: Path, scenarios: tuple) -> dict:
    """Use exactly the supplied horizon. No interpolation, fitting or benchmark search."""
    _check(
        scenarios
        and all(s in SCENARIOS for s in scenarios)
        and len(set(scenarios)) == len(scenarios),
        "Missing, duplicate or unknown scenario",
    )
    root = Path(out) / "private" / "accounts"
    audit, controls, books = {}, {}, {}
    for scenario in scenarios:
        source = root / LONG / scenario
        long_nav = pd.read_parquet(source / "nav.parquet", columns=["trade_date", *INPUT])
        trades = pd.read_parquet(source / "trades.parquet", columns=["actual_exit_date", "ret"])
        nav = simulate(index_close, long_nav)
        _check(
            pd.DatetimeIndex(trades.actual_exit_date).isin(index_close.index).all()
            and np.isfinite(trades.ret.to_numpy(dtype=float)).all(),
            "Invalid stock exits",
        )
        if scenario == "ALLNAN":
            _check(
                trades.empty
                and nav.market_value.eq(0).all()
                and nav[list(FLOWS)].eq(0).all().all(),
                "Cash control contains activity",
            )
        if scenario in ("S0", "FUTURE"):
            controls[scenario] = nav
        books[scenario] = source, nav, trades
    extra = {}
    if set(controls) == {"S0", "FUTURE"}:
        # The long signal perturbation is paired with the unchanged market index.
        cut = pd.Timestamp(
            "2022-12-30"
            if index_close.index[-1] <= pd.Timestamp("2023-12-29")
            else "2024-12-31"
        )
        mask = index_close.index <= cut
        _check(mask.any() and not mask.all(), "Perturbation interval not covered")
        pd.testing.assert_frame_equal(
            controls["S0"].loc[mask], controls["FUTURE"].loc[mask], check_exact=True
        )
        extra["future"] = {
            "passed": True,
            "cut": str(cut.date()),
            "identical_nav_days": int(mask.sum()),
        }
    for scenario, (source, nav, trades) in books.items():
        detail = _audit(nav, trades)
        folder = root / CODE / scenario
        folder.mkdir(parents=True, exist_ok=True)
        for kind, frame in (("nav", nav), ("trades", trades)):
            name = kind + ".parquet"
            frame.to_parquet(folder / name, index=False)
            detail["long_" + kind + "_sha256"] = _digest(source / name)
            detail[kind + "_sha256"] = _digest(folder / name)
        audit[scenario] = detail
    # Canonicalize daily dates and prices for an independent input fingerprint.
    series = sha256(_dates(index_close.index).asi8.astype("<i8").tobytes())
    series.update(index_close.to_numpy(dtype="<f8").tobytes())
    return {
        "code": CODE,
        "long_code": LONG,
        "index_close_sha256": series.hexdigest(),
        "method": "Prior close long weight times prior hedged equity sets the short. Daily long returns and stock flows scale by prior relative equity. Reset at the close to match marked stock value after fees. Mark terminal exposures without liquidation.",
        "costs": {
            "annual_carry": CARRY,
            "sessions": SESSIONS,
            "one_way_hedge_bps": FEE * 10_000,
            "stock_fees": "Scaled from the matching long scenario. Total fees include stock costs, carry and hedge transfers.",
        },
        "limitations": "Return overlay with fractional notional. No futures delivery, margin, tracking or funding execution model. Equal value may leave residual beta. Stock exits and trade win rates are inherited from the long account. Hedge PnL and costs affect only portfolio returns.",
        "turnover": "Stock turnover uses half the sum of scaled purchases and sales. Hedge turnover uses the absolute one-way transfer. Each is divided by prior equity, averaged over daily returns and multiplied by 252.",
        "scenarios": audit,
        **extra,
    }
