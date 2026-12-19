"""Development-only native market with end-of-window marks, no future bars."""

from __future__ import annotations

import json
from datetime import date
from multiprocessing import get_context

import pandas as pd
from zyquant.data import DataSnapshot

import first_board_hermes.fixed_sleeve_backtest as engine
from core.local_executor import round7_fixed_sleeve_config, run_local_fixed_sleeve_backtest
from core.paths import SNAPSHOT_RELATIVE, stock_path
from core.round40.accounts import scenarios, top
from core.round40.contract import ARCHIVE, KEY, ROOT, digest, require, save
from first_board_hermes.fixed_sleeve_backtest import prepare_fixed_sleeve_market

from .development import (
    END,
    LAST_SIGNAL,
    OUT,
    PRIVATE,
    START,
    baseline_trades,
    original,
    window,
)

_MKT = None
_TASKS = {}


def market():
    global _MKT
    require(
        engine.__file__
        and digest(ROOT / "src/first_board_hermes/fixed_sleeve_backtest.py")
        == digest_file(engine.__file__),
        "Use checkout engine for cutoff marks",
    )
    snap = DataSnapshot(stock_path(SNAPSHOT_RELATIVE), verify_hashes=False)
    cache = PRIVATE / "market.parquet"
    provenance = PRIVATE / "market.json"
    if not cache.exists() or not provenance.exists():
        bars = snap.table(
            "daily_raw",
            start=date(2017, 12, 2),
            end=END.date(),
            cutoff=snap.metadata.as_of_date,
            fields=[
                "trade_date",
                "instrument_id",
                "open",
                "high",
                "low",
                "close",
                "pre_close",
                "volume",
                "paused",
                "limit_up",
                "limit_down",
            ],
        )
        bars.to_parquet(cache, index=False)
        save(provenance, {"snapshot": snap.metadata.fingerprint, "sha256": digest(cache)})
    else:
        meta = json.loads(provenance.read_text())
        require(
            snap.metadata.fingerprint == meta["snapshot"] and digest(cache) == meta["sha256"],
            "Market changed",
        )
        bars = pd.read_parquet(cache)
    require(pd.to_datetime(bars.trade_date).max() == END, "Unexpected extension beyond 2023")
    _MKT = prepare_fixed_sleeve_market(bars, ma_window=5)
    require(_MKT.market_lookup.index.is_unique, "Market keys")
    return _MKT


def digest_file(name):
    from pathlib import Path

    return digest(Path(name))


def verify_parent(nav, trades):
    hist = window(ARCHIVE / "nav.parquet", "trade_date", ["trade_date", "total_asset"])
    pd.testing.assert_frame_equal(
        nav.reset_index(drop=True),
        hist.reset_index(drop=True),
        check_exact=True,
        check_dtype=False,
    )
    expected = baseline_trades()
    pd.testing.assert_frame_equal(
        trades.reset_index(drop=True),
        expected[trades.columns].reset_index(drop=True),
        check_exact=True,
        check_dtype=False,
    )


def account(task):
    code, scenario = task
    frame, hooks = _TASKS[task]
    require(frame.signal_date.between(START, LAST_SIGNAL).all(), "Signal boundary")
    config = round7_fixed_sleeve_config(exit_mode="close_from_d2")
    require(
        config.costs.sell_tax_bps == 5 and config.rank_name_budget_nav_fractions == (0.3, 0.1),
        "Frozen costs and sizes",
    )
    result = run_local_fixed_sleeve_backtest(
        frame,
        _MKT,
        config=config,
        start_date=START.date(),
        end_date=END.date(),
        validation_hooks={"allow_terminal_open": True, **(hooks or {})},
    )
    nav = result["nav"][["trade_date", "total_asset"]]
    t = result["trades"]
    met = result["report"]["metrics"]
    require(
        met["max_live_sleeves"] <= 2
        and min(met["minimum_sleeve_cash"], met["minimum_cash"]) >= -1e-9
        and met["asset_identity_max_abs"] <= 1e-6,
        "Accounting",
    )
    require(nav.trade_date.max() == END and t.actual_exit_date.max() <= END, "Evaluation clock")
    if scenario == "S0" and code == "R7_REF":
        verify_parent(nav, t)
    path = PRIVATE / "accounts" / code / scenario
    path.mkdir(exist_ok=True, parents=True)
    for name, df in [("orders", frame), ("nav", nav), ("trades", t)]:
        df.to_parquet(path / (name + ".parquet"), index=False)
    receipt = {
        "code": code,
        "scenario": scenario,
        "terminal_positions": int(met["terminal_positions"]),
        "last_exit": str(t.actual_exit_date.max().date()),
        "last_nav": str(nav.trade_date.max().date()),
        "trades": len(t),
        "accounting_verified": True,
        "sell_tax_bps": 5,
        "extra_bps": (hooks or {}).get("buy_extra_slippage_bps", 0),
        **{
            name + "_sha256": digest(path / (name + ".parquet"))
            for name in ("orders", "trades", "nav")
        },
    }
    print("Verified", task, len(t), flush=True)
    return receipt


def execute(orders):
    m = market()
    events = m.market_lookup
    ids = pd.concat([df[KEY] for df in orders.values()]).drop_duplicates().set_index(KEY).index
    nxt = ids.get_level_values(0).map(pd.Series(m.calendar, index=m.calendar).shift(-1))
    d1 = events.reindex(pd.MultiIndex.from_arrays([nxt, ids.get_level_values(1)])).set_axis(ids)
    opening = pd.DataFrame(
        {
            "gap": d1.open / events.close.reindex(ids) - 1,
            "sealed": (d1.open + 1e-6 >= d1.limit_up - 0.005)
            & d1.limit_up.between(0, 99999, inclusive="neither"),
        }
    )
    for code, f in orders.items():
        for name, (data, hooks) in scenarios(f, opening).items():
            _TASKS[code, name] = (data, hooks)
    first = account(("R7_REF", "S0"))
    jobs = [k for k in _TASKS if k != ("R7_REF", "S0")]
    with get_context("fork").Pool(6) as pool:
        receipts = [first, *pool.map(account, jobs, chunksize=1)]
    save(OUT / "native_receipts.json", receipts)


if __name__ == "__main__":
    market()
    _TASKS["R7_REF", "S0"] = (top(original()), None)
    save(OUT / "anchor.json", account(("R7_REF", "S0")))
