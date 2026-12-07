"""Path-independent opportunities priced with the exact native R7 engine."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from core.local_executor import round7_fixed_sleeve_config, run_local_fixed_sleeve_backtest
from core.round27.io import write_json, write_parquet
from core.round30_r7_v1 import accounts as native
from core.round34_r7_v1.baseline import E0
from core.stock_readonly import sha256_file

REFERENCE = 120_000.0
_MARKET = None


def opportunity(date, top, market, *, asof):
    calendar = market.calendar
    session = calendar.get_loc(date)
    if top.empty:
        return {"date": date, "status": "NO_CANDIDATE", "matured_at": pd.NaT, "target": np.nan,
                "downside": np.nan, "fills": 0, "rejections": 0}
    if session + 2 >= len(calendar) or calendar[session + 2] > asof:
        return {"date": date, "status": "PENDING", "matured_at": pd.NaT, "target": np.nan,
                "downside": np.nan, "fills": 0, "rejections": 0}
    entry = calendar[session + 1]
    config = round7_fixed_sleeve_config()
    quotes = market.market_lookup
    missing = any((entry, instrument) not in quotes.index for instrument in top.instrument_id)
    final = calendar.get_indexer([pd.Timestamp(asof)], method="pad")[0]
    stop = min(final, session + 20)
    while True:
        result = run_local_fixed_sleeve_backtest(
            top.assign(allocation_multiplier=1.0), market, config=config, start_date=date,
            end_date=calendar[stop], validation_hooks={"allow_terminal_open": True})
        nav = result["nav"]
        live = bool(nav.iloc[-1]["market_value"] > 0)
        if not live or stop == final:
            break
        stop = min(final, session + (stop - session) * 2)
    trades, rejected = result["trades"], result["rejections"]
    buys = rejected.loc[rejected.event.eq("buy_rejected")] if "event" in rejected else rejected
    missing |= "reason" in buys and bool(buys.reason.isin({"unavailable_bar", "bar_missing", "missing_bar"}).any())
    closed = len(trades)
    maturity = (max(entry, trades.actual_exit_date.max()) if closed else entry) + pd.Timedelta(hours=16)
    pnl = float((trades.sell_proceeds - trades.buy_cost + trades.cash_dividend).sum()) if closed else 0.0
    status = "DATA_MISSING" if missing else "PENDING" if live else "LEGAL_REJECTION" if not closed else "VALID"
    known = status in {"VALID", "LEGAL_REJECTION"}
    return {"date": date, "status": status, "matured_at": maturity if known else pd.NaT,
            "target": pnl / REFERENCE if known else np.nan,
            "downside": max(-pnl / REFERENCE, 0.0) if known else np.nan,
            "fills": closed + (len(result["positions"].loc[result["positions"].trade_date.eq(calendar[stop])]) if live else 0), "rejections": len(buys)}


def _one(task):
    date, top, asof = task
    return opportunity(date, top, _MARKET, asof=asof)


def prepare(root, inherited, workers, *, end="2023-12-31", force=False):
    global _MARKET
    dest = root / f"private/opportunities-through-{end}.parquet"
    proof = dest.with_suffix(".json")
    ranked_path = root / "private/strategies" / E0 / "pre_risk_fused.parquet"
    risk_path = root / "private/strategies" / E0 / "daily_risk.parquet"
    market_path = root / "data/market.parquet"
    index = {"top2_source_sha256": sha256_file(ranked_path), "risk_source_sha256": sha256_file(risk_path),
             "market_sha256": sha256_file(market_path), "cutoff": end, "reference_cny": REFERENCE,
             "implementation_sha256": sha256_file(Path(__file__))}
    if not force and dest.exists() and proof.exists():
        from core.round30_r7_v1.baseline import read

        memo = read(proof)
        if memo["identity"] == index and memo["output_sha256"] == sha256_file(dest):
            return pd.read_parquet(dest)
    if native.MARKET is None:
        native.setup_market(root, inherited)
    _MARKET = native.MARKET
    ranked = pd.read_parquet(ranked_path, filters=[("signal_date", "<=", pd.Timestamp(end))])
    risk = pd.read_parquet(risk_path, filters=[("signal_date", "<=", pd.Timestamp(end))])
    ranked = ranked.sort_values(["signal_date", "score", "instrument_id"], ascending=[True, False, True])
    groups = dict(tuple(ranked.groupby("signal_date", sort=False)))
    horizon = pd.Timestamp(end)
    tasks = [(date, groups.get(date, ranked.iloc[:0]).head(2), horizon)
             for date in _MARKET.calendar if pd.Timestamp("2018-01-01") <= date <= horizon]
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        rows = list(pool.map(_one, tasks, chunksize=8))
    data = pd.DataFrame(rows).merge(risk.rename(columns={"signal_date": "date"})[["date", "allocation_multiplier"]],
                                    on="date", how="left", validate="one_to_one")
    write_parquet(dest, data)
    write_json(proof, {"identity": index, "output_sha256": sha256_file(dest),
                       "status_counts": {key: int(n) for key, n in data.status.value_counts().items()}})
    write_json(root / "audit" / f"opportunity_counts_{end}.json", {
        "reference_cny": REFERENCE, "cutoff": end, "source_hashes": index,
        "counts": [{"group": str(group), "status": state, "dates": len(part)}
                   for (group, state), part in data.groupby(
                       [pd.cut(data.allocation_multiplier, [-1., 0., 1.01], labels=["E0_ZERO", "E0_POSITIVE"]),
                        "status"], dropna=False, observed=True)],
    })
    return data
