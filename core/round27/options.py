"""Rebuild the Round 16 option signal through the Round 27 close."""

from __future__ import annotations

import json

import pandas as pd

from ..round16.chain import build_chain
from ..round16.factors import _build_underlying_daily, _market_daily, load_factor_daily
from ..round16.iv import calculate_iv
from .io import SNAPSHOT_END, IncompleteInputs, file_entry, target_calendar, write_json, write_parquet


def _parts(root):
    files = sorted(root.glob("part-*.parquet"))
    if not files:
        raise IncompleteInputs(f"期权文件缺失：{root.name}")
    return pd.concat((pd.read_parquet(path) for path in files), ignore_index=True)


def prepare_options(raw, output):
    acquisition = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    if acquisition["status"] != "COMPLETE":
        raise IncompleteInputs("AmazingData 期权采集未完成")
    expected = target_calendar(pd.read_parquet(raw / "calendar.parquet"))
    contracts = pd.read_parquet(raw / "option_codes.parquet")["code"]
    metadata = _parts(raw / "option_basic")
    missing = set(contracts) - set(metadata["MARKET_CODE"].astype(str))
    if missing:
        raise IncompleteInputs(f"{len(missing)} 个期权合约缺少资料")
    metadata = metadata.drop_duplicates("MARKET_CODE", keep="last")
    bars = _parts(raw / "option_daily")
    etf = pd.read_parquet(raw / "etf_daily.parquet")
    chain = build_chain(bars, metadata, etf)
    volatility = calculate_iv(chain.loc[chain["valid_quote"].fillna(False)])
    daily = _market_daily(_build_underlying_daily(volatility, etf))
    cut = pd.Timestamp(SNAPSHOT_END)
    historical = load_factor_daily()
    historical["trade_date"] = pd.to_datetime(historical["trade_date"])
    history = historical.loc[historical["trade_date"].le(cut)]
    new = daily.loc[daily["trade_date"].gt(cut)]
    required = expected[expected > cut]
    coverage = pd.DatetimeIndex(new.loc[new["PUT_SKEW25"].notna(), "trade_date"])
    missing_days = required.difference(coverage)
    combined = pd.concat([history, new], ignore_index=True).sort_values("trade_date")
    write_parquet(output / "option_factors_daily.parquet", combined)
    report = {
        "status": "COMPLETE" if missing_days.empty else "INCOMPLETE",
        "input_option_rows": len(bars), "input_contracts": len(contracts),
        "chain_rows": len(chain), "valid_iv_rows": int(volatility["iv"].notna().sum()),
        "missing_forward_sessions": [str(day.date()) for day in missing_days],
        "file": file_entry(output / "option_factors_daily.parquet", output, source="Round 16 and AmazingData", date_column="trade_date"),
    }
    write_json(output / "option_coverage.json", report)
    return report
