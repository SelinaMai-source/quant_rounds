"""Construct the forward candidate panel from the original factor definitions."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd

from ..paths import SNAPSHOT_RELATIVE, stock_path
from ..round7.contract import FIVE_FEATURES, MARKET_CONTEXT, TEN_HEAD
from ..stock_readonly import ensure_stock_src_on_path
from .hermes import _module, supplement_table
from .io import END, SIGNAL_HISTORY_END, SNAPSHOT_END, IncompleteInputs, calendar_index, file_entry, target_calendar, write_json, write_parquet

KEYS = ["trade_date", "instrument_id"]
RAW_COLUMNS = [*KEYS, "open", "high", "low", "close", "pre_close", "volume", "amount", "paused", "limit_up", "limit_down"]
OLD_MINUTE = stock_path("data/source_snapshots/amazingdata-cn-a-close-limit-min1-20220104-20260724-v1/minute_bars")
OLD_MICRO = stock_path("data/source_snapshots/hermes-first-board-microstructure-20220104-20260724-v1/daily_microstructure/part-000.parquet")
MICRO_NAMES = {"PCV": "h1_consistent_buy_ratio", "BCVP_15MIN": "h1_last15m_volume_ratio"}


def _dates(frame):
    return frame.assign(trade_date=pd.to_datetime(frame["trade_date"]).dt.normalize())


def _px_amount_corr(block):
    returns = np.log(block["close"].astype(float)).diff()
    amount = block["amount"].astype(float)
    if returns.dropna().eq(0).all():
        return 0.0
    return returns.corr(amount) if amount.iloc[1:].std() > 0 else np.nan


def minute_features(directory, selection):
    from first_board_hermes.single_model import compute_minute_extension_factors

    frames = []
    missing = []
    for day, wanted in selection.groupby("trade_date", sort=True):
        path = (OLD_MINUTE / f"trade_date={day.date()}" / "part.parquet"
                if day.date() <= SNAPSHOT_END else directory / f"{day.date()}.parquet")
        if not path.is_file():
            missing.append(str(day.date()))
            continue
        bars = _dates(pd.read_parquet(path)).sort_values(["instrument_id", "bar_time"])
        bars = bars.merge(wanted[KEYS], on=KEYS, validate="many_to_one")
        counts = bars.groupby("instrument_id").size()
        bad = wanted.loc[~wanted["instrument_id"].isin(counts.loc[counts.ge(240)].index)]
        if not bad.empty:
            missing.append(f"{day.date()} ({len(bad)} 个候选证券)")
            continue
        factors = _dates(compute_minute_extension_factors(bars, wanted))
        rows = [{"trade_date": day, "instrument_id": instrument, "g_prim_px_vol_corr": _px_amount_corr(block)}
                for instrument, block in bars.groupby("instrument_id", sort=False)]
        frames.append(factors.merge(pd.DataFrame(rows), on=KEYS, validate="one_to_one"))
    if missing:
        raise IncompleteInputs(f"候选股分钟线缺口：{', '.join(missing)}")
    return pd.concat(frames, ignore_index=True)


def _microstructure(directory, selection):
    old = _dates(pd.read_parquet(OLD_MICRO, columns=[*KEYS, *MICRO_NAMES.values()]))
    new = selection.loc[selection["trade_date"].gt(pd.Timestamp(SNAPSHOT_END)), KEYS].copy()
    if new.empty:
        return old
    micro = _dates(supplement_table(directory, "stock_microstructure"))
    micro["ticker_symbol"] = micro["ticker_symbol"].astype(str).str.zfill(6)
    micro = micro.sort_values("source_updated_at", kind="stable").drop_duplicates(["trade_date", "ticker_symbol"], keep="last")
    micro = micro.rename(columns=MICRO_NAMES)
    new["ticker_symbol"] = new["instrument_id"].str.split(".", n=1).str[0]
    new = new.merge(micro[["trade_date", "ticker_symbol", *MICRO_NAMES.values()]], on=["trade_date", "ticker_symbol"], how="left", validate="many_to_one")
    return pd.concat([old, new.drop(columns="ticker_symbol")], ignore_index=True)


def _market_frames(snapshot, calendar, first):
    from zyquant.data import DataSnapshot

    old = DataSnapshot(stock_path(SNAPSHOT_RELATIVE), verify_hashes=False)
    latest = snapshot.metadata.as_of_date
    if latest < END:
        raise IncompleteInputs(f"Hermes 正式快照截至 {latest}，需要覆盖 {END}")
    begin = date(2010, 1, 1)
    old_cutoff = old.metadata.as_of_date
    if old_cutoff != SNAPSHOT_END:
        raise IncompleteInputs(f"冻结行情快照日期不一致：{old_cutoff}")
    raw_columns = RAW_COLUMNS
    raw_recent = _dates(snapshot.table("daily_raw", start=first, end=END, cutoff=latest, fields=raw_columns))
    close_candidates = raw_recent.loc[(raw_recent["volume"].gt(0) & ~raw_recent["paused"]
                                        & raw_recent["limit_up"].gt(0) & raw_recent["close"].ge(raw_recent["limit_up"] - 1e-4)), KEYS]
    ids = sorted(close_candidates["instrument_id"].unique())
    raw_history = _dates(old.table("daily_raw", start=begin, end=SNAPSHOT_END, cutoff=old_cutoff, fields=raw_columns, instruments=ids))
    raw_forward = raw_recent.loc[raw_recent["trade_date"].gt(pd.Timestamp(SNAPSHOT_END)) & raw_recent["instrument_id"].isin(ids)]
    raw = pd.concat([raw_history, raw_forward], ignore_index=True)
    post_fields = [*KEYS, "close_post"]
    post_old = _dates(old.table("daily_post_adjusted", start=begin, end=SNAPSHOT_END, cutoff=old_cutoff, fields=post_fields, instruments=ids))
    post_new = _dates(snapshot.table("daily_post_adjusted", start=SNAPSHOT_END, end=END, cutoff=latest, fields=post_fields, instruments=ids))
    post = pd.concat([post_old, post_new.loc[post_new["trade_date"].gt(pd.Timestamp(SNAPSHOT_END))]], ignore_index=True)
    historic_days = _dates(old.table("trade_calendar", start=begin, end=SNAPSHOT_END, cutoff=old_cutoff, fields=["trade_date", "exchange"]))
    days = pd.DatetimeIndex(historic_days.loc[historic_days["exchange"].eq("XSHG"), "trade_date"]).union(calendar_index(calendar)).sort_values()
    trading = pd.DataFrame({"trade_date": days, "cal_idx": np.arange(len(days))})
    return raw, post, trading, raw_recent


def prepare_equity(snapshot, inputs, out):
    ensure_stock_src_on_path()
    from first_board_hermes.candidate_alignment import apply_ai071_candidate_filters
    from first_board_hermes.dataset import _attach_direct_features, _attach_labels, _compute_daily_features
    from first_board_hermes.single_model import symmetric_change
    from first_board_hermes.universe import eligibility_mask, resolve_daily_members
    cutoff = snapshot.metadata.as_of_date
    supplement = inputs / "hermes_supplement"
    metadata = json.loads((supplement / "manifest.json").read_text(encoding="utf-8"))
    if metadata["status"] != "ACQUIRED":
        raise IncompleteInputs(metadata["reason"])

    calendar = pd.read_parquet(inputs / "amazingdata" / "calendar.parquet")
    dates = target_calendar(calendar)
    existing = pd.read_parquet(TEN_HEAD.panel_dir / "candidate_panel.parquet", columns=[*KEYS, *FIVE_FEATURES, "label_reject_reason"])
    existing = _dates(existing)
    bridge = existing.loc[existing["trade_date"].gt(pd.Timestamp(SIGNAL_HISTORY_END))]
    first_new = bridge["trade_date"].max().date()
    raw, post, trading, market = _market_frames(snapshot, calendar, first_new)
    actual = pd.DatetimeIndex(market["trade_date"].unique()).sort_values()
    if not dates.difference(actual).empty:
        raise IncompleteInputs(f"Hermes 官方行情缺少 {len(dates.difference(actual))} 个交易日")
    daily = _compute_daily_features(raw, post, trading)
    sample = daily.loc[daily["is_first_board_hard"] & daily["trade_date"].gt(pd.Timestamp(first_new))].copy()
    sample = _attach_direct_features(sample, snapshot, first_new, END, cutoff, include_money_flow=False)

    st = snapshot.table("special_treatment", cutoff=cutoff)
    membership = pd.DataFrame({"universe_id": "CN_ALL_A", "instrument_id": sorted(sample["instrument_id"].unique()),
                               "effective_from": sample["trade_date"].min(), "effective_to": pd.NaT})
    by_day = resolve_daily_members(membership, st, sample["trade_date"].dt.date.unique())
    sample["universe_eligible"] = eligibility_mask(sample["trade_date"], sample["instrument_id"], by_day)
    candidates, _, filter_audit = apply_ai071_candidate_filters(sample, daily, trading)
    if candidates.empty:
        raise IncompleteInputs("AI_07.21 原版候选池为空")
    candidates = _attach_labels(candidates, daily, trading)
    next_open = daily[[*KEYS, "open", "pre_close", "paused", "volume"]].rename(columns={"trade_date": "next1_date"})
    candidates = candidates.merge(next_open, on=["next1_date", "instrument_id"], how="left", suffixes=("", "_next"), validate="many_to_one")
    buyable = ~candidates["paused_next"].astype("boolean").fillna(True) & candidates["volume_next"].gt(0)
    buyable &= candidates["open_next"].gt(0) & candidates["pre_close_next"].gt(0)
    candidates["d1_open_gap"] = (candidates["open_next"] / candidates["pre_close_next"] - 1.0).where(buyable)

    selection = market.loc[(market["volume"].gt(0) & ~market["paused"]
                           & market["limit_up"].gt(0) & market["close"].ge(market["limit_up"] - 1e-4)), [*KEYS, "limit_up"]]
    minute = minute_features(inputs / "minutes", candidates[[*KEYS, "limit_up"]])
    micro = _microstructure(supplement, candidates)
    limit_fields = [*KEYS, "limit_type", "first_limit_value", "last_limit_value", "close_limit_value"]
    limits = _dates(snapshot.table("daily_limit_events", start=first_new, end=END, cutoff=cutoff, fields=limit_fields))
    up = limits.loc[limits["limit_type"].str.lower().eq("up")].copy()
    up["h5_last_first_limit_value_change_sym"] = symmetric_change(up["last_limit_value"], up["first_limit_value"])
    money = _dates(snapshot.table("daily_money_flow", start=first_new, end=END, cutoff=cutoff,
                                  fields=[*KEYS, "net_inflow_l", "retail_net_inflow", "turnover_value"]))
    turnover = money["turnover_value"].replace(0, np.nan)
    money["h4_large_net_to_turnover"] = money["net_inflow_l"] / turnover
    money["h4_retail_net_to_turnover"] = money["retail_net_inflow"] / turnover
    stock_builder = _module("build_first_board_single_model_assets")
    industry = snapshot.table("industry_membership", cutoff=cutoff)
    industry_features = stock_builder.compute_industry_features(selection, limits, market, industry, trading)

    for frame, names in [(minute, ["g_prim_px_vol_corr", "fb_close_seal_streak_norm", "fb_last30_amount_ratio"]),
                         (micro, list(MICRO_NAMES.values())), (up, ["h5_last_first_limit_value_change_sym"]),
                         (money, ["h4_large_net_to_turnover", "h4_retail_net_to_turnover"]),
                         (industry_features, ["ind_seal_rate_excess"])]:
        candidates = candidates.merge(frame[[*KEYS, *names]], on=KEYS, how="left", validate="one_to_one")
    used = candidates["trade_date"].lt(dates[-2])
    core = [*MICRO_NAMES.values(), "h5_last_first_limit_value_change_sym", "ind_seal_rate_excess"]
    coverage = candidates.loc[used, core].notna().groupby(candidates.loc[used, "trade_date"]).sum()
    missing = {name: [str(day.date()) for day in coverage.index[coverage[name].eq(0)]] for name in core}
    missing = {name: days for name, days in missing.items() if days}
    if missing:
        raise IncompleteInputs(f"Hermes 原因子存在整日空缺：{missing}")

    prepared = pd.concat([bridge, candidates[bridge.columns]], ignore_index=True).sort_values(KEYS)
    history_context = _dates(pd.read_parquet(MARKET_CONTEXT))
    extension = stock_builder.compute_market_context(selection, market, limits, trading)
    context = pd.concat([history_context, extension.loc[extension["trade_date"].gt(pd.Timestamp(SNAPSHOT_END))]], ignore_index=True)
    if not dates.difference(pd.DatetimeIndex(context["trade_date"])).empty:
        raise IncompleteInputs("市场宽度日期覆盖不齐")
    assets = {"calendar.parquet": calendar, "market.parquet": market, "context.parquet": context, "candidates.parquet": prepared}
    for name, frame in assets.items():
        write_parquet(out / name, frame)
    report = {"status": "COMPLETE", "snapshot_id": snapshot.metadata.dataset_id,
              "snapshot_fingerprint": snapshot.metadata.fingerprint, "candidate_filter": filter_audit,
              "normalization_quality": getattr(snapshot.metadata, "quality", None),
              "files": [file_entry(out / name, out, source="Hermes and AmazingData", date_column="trade_date") for name in assets]}
    write_json(out / "equity_coverage.json", report)
    return report
