"""Backtest verification and the two-table Round 27 deliverable."""

from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..local_executor import round7_fixed_sleeve_config, run_local_fixed_sleeve_backtest, write_backtest_artifacts
from ..paths import MARKET_END, PREDICTION_START, RESULT_ROOT, SNAPSHOT_RELATIVE, stock_path
from ..round7.contract import MARKET_CONTEXT
from ..round16.factors import load_factor_daily
from ..stock_readonly import ensure_stock_src_on_path, load_prepared_market, sha256_file
from .io import END, INITIAL_CASH, KEYS, MONTH_COUNTS, ROOT, SIGNAL_HISTORY_END, START, IncompleteInputs, calendar_index, file_entry, target_calendar, write_json, write_parquet, write_text
from .strategy import MODEL_NAME, PORTFOLIO, blend_forward, build_overlays, eligible_forward_heads, frozen_p1_weights, original_signal_inputs, p1_scores, score_heads

ANCHORS = (
    "round7/R7_FS01122_DUAL90_10_CLEAN",
    "replay_round7/round4/R4_E_top1_minus_median",
    "round8/R8_E02",
    "replay_r7_caliber/v4_R9_B03",
    "replay_r7_caliber/v5_R16_O01",
    "round23_5/bt/P1_BASE_A099",
)
WEIGHTS_PATH = RESULT_ROOT / "round23_5" / "selected_parameters_by_fold.csv"
LEDGERS = ("trades", "rejections", "positions", "sleeve_states", "nav", "cashflows", "costs")
YEAR_START = date(2026, 1, 1)
YEAR_MONTH_COUNTS = {
    "2026-01": 20, "2026-02": 14, "2026-03": 22, "2026-04": 21, "2026-05": 18, "2026-06": 21,
    **MONTH_COUNTS,
}


def _snapshot():
    from zyquant.data import DataSnapshot

    return DataSnapshot(stock_path(SNAPSHOT_RELATIVE), verify_hashes=False)


def _window_calendar(inputs, start):
    forward = target_calendar(pd.read_parquet(inputs / "calendar.parquet"))
    if start == START:
        return forward
    if start != YEAR_START:
        raise ValueError(f"unsupported Round 27 start date: {start}")
    snapshot = _snapshot()
    history = snapshot.table("trade_calendar", start=start, end=snapshot.metadata.as_of_date,
                             cutoff=snapshot.metadata.as_of_date, fields=["trade_date", "exchange"])
    past = calendar_index(history.loc[history["exchange"].eq("XSHG")].sort_values("trade_date"))
    overlap = past[past >= pd.Timestamp(START)]
    if overlap.empty or not overlap.equals(forward[forward <= past[-1]]):
        raise IncompleteInputs("冻结快照与 Round 27 的重叠交易日不一致")
    calendar = past[past < pd.Timestamp(START)].append(forward)
    counts = pd.Series(calendar.to_period("M").astype(str)).value_counts().to_dict()
    if counts != YEAR_MONTH_COUNTS:
        raise IncompleteInputs(f"1–11 月的交易日覆盖不齐：{counts}")
    return calendar


def _window_bars(inputs, start):
    forward = pd.read_parquet(inputs / "market.parquet")
    if start == START:
        return forward
    snapshot = _snapshot()
    history = snapshot.table("daily_raw", start=start - timedelta(days=30), end=START - timedelta(days=1),
                             cutoff=snapshot.metadata.as_of_date, fields=forward.columns.tolist())
    history["trade_date"] = pd.to_datetime(history["trade_date"])
    return pd.concat([history, forward], ignore_index=True)


def _run_root(start):
    return ROOT if start == START else ROOT / f"{start}_{END}"


def _run(scores, market, start, end):
    dates = pd.to_datetime(scores["signal_date"]).dt.date
    return run_local_fixed_sleeve_backtest(
        scores.loc[dates.between(start, end)], market,
        config=round7_fixed_sleeve_config(exit_mode="close_from_d2"),
        start_date=start, end_date=end,
    )


def run_historical_parity():
    alpha, heads, panel = original_signal_inputs()
    context = pd.read_parquet(MARKET_CONTEXT)
    scores, audit = build_overlays(alpha, heads, panel, context, load_factor_daily(), p1_scores(frozen_p1_weights(WEIGHTS_PATH)))
    prepared = load_prepared_market(warmup_ma5=True)["prepared"]
    checks = []
    for (_, code, _), anchor, overlay in zip(PORTFOLIO, ANCHORS, scores, strict=True):
        result = _run(overlay, prepared, PREDICTION_START, MARKET_END)
        path = RESULT_ROOT / anchor
        nav = pd.read_parquet(path / "nav.parquet")
        trades = pd.read_parquet(path / "trades.parquet")
        trade_keys = ["signal_date", "instrument_id", "entry_date", "actual_exit_date", "quantity"]
        comparable = [key for key in trade_keys if key in trades and key in result["trades"]]
        got = result["trades"][comparable].sort_values(comparable).reset_index(drop=True)
        want = trades[comparable].sort_values(comparable).reset_index(drop=True)
        nav_dates = result["nav"]["trade_date"].equals(nav["trade_date"])
        max_diff = float((result["nav"]["total_asset"] - nav["total_asset"]).abs().max()) if nav_dates else None
        same_trades = got.equals(want)
        row = {"code": code, "nav_max_abs": max_diff, "actual_trades": len(got), "reference_trades": len(want), "same_trade_keys": same_trades}
        row["pass"] = bool(nav_dates and max_diff <= 1e-4 and same_trades)
        checks.append(row)
        print(f"历史核对 {code} {'PASS' if row['pass'] else 'FAIL'}，{len(got)} 笔，NAV 最大差 {max_diff}", flush=True)
    passed = all(row["pass"] for row in checks)
    manifest = {"status": "PASS" if passed else "FAIL", "checks": checks, "clean_risk_thresholds": audit["clean_risk_thresholds"]}
    write_json(ROOT / "historical_parity.json", manifest)
    if not passed:
        raise IncompleteInputs("历史账本一致性未通过")
    return manifest


def _checked_inputs(inputs):
    manifest_path = inputs / "manifest.json"
    if not manifest_path.is_file():
        raise IncompleteInputs(f"准备数据未齐：{manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["status"] != "COMPLETE":
        raise IncompleteInputs("准备数据覆盖检查未通过")
    for file in manifest["files"]:
        path = inputs / file["path"]
        if not path.is_file() or file["sha256"] != sha256_file(path):
            raise IncompleteInputs(f"输入哈希校验失败：{path.name}")
    return sha256_file(manifest_path)


def _slice(frame, col, start, end):
    dates = pd.to_datetime(frame[col]).dt.date
    return frame.loc[dates.between(start, end)].reset_index(drop=True)


def _metrics(nav, trades, report, calendar):
    if not pd.DatetimeIndex(nav["trade_date"]).equals(calendar):
        raise IncompleteInputs("实际 NAV 日期未覆盖全部评价日")
    values = nav.set_index("trade_date")["total_asset"].astype(float)
    if not np.isfinite(values).all() or values.le(0).any() or values.iloc[0] != INITIAL_CASH:
        raise IncompleteInputs("净值非有限、为负或不符合空仓起跑")
    if not np.allclose(values, nav["cash"].to_numpy() + nav["market_value"].to_numpy(), rtol=0, atol=1e-6):
        raise IncompleteInputs("净值账本资产恒等式校验失败")
    if len(trades):
        for field in ("entry_date", "actual_exit_date"):
            if not pd.to_datetime(trades[field]).between(calendar[0], calendar[-1]).all():
                raise IncompleteInputs("已完成交易超出评价窗")
    month_end = values.groupby(values.index.to_period("M")).last()
    monthly = month_end / month_end.shift(1, fill_value=INITIAL_CASH) - 1.0
    total = float(values.iloc[-1] / INITIAL_CASH - 1.0)
    if not math.isclose(float((1 + monthly).prod() - 1), total, abs_tol=1e-12):
        raise IncompleteInputs("分月收益与累计收益不一致")
    metrics = report["metrics"]
    if metrics["completed_trades"] != len(trades) or not math.isclose(metrics["total_return"], total, abs_tol=1e-12):
        raise IncompleteInputs("正式引擎摘要与逐日账本不一致")
    return {"sharpe": metrics["sharpe_zero_rate"], "cagr": metrics["annualized_return"], "total": total,
            "max_dd": metrics["max_drawdown"], "trades": len(trades),
            "terminal_positions": metrics["terminal_positions"], "monthly": dict(zip(monthly.index.astype(str), monthly.astype(float)))}


def _p1_comparison(run_root):
    v5 = run_root / "strategies" / "R16_O01"
    p1 = run_root / "strategies" / "P1_BASE_A099"
    comparison = {}
    for name, keys in (("signals", KEYS), ("trades", [*KEYS, "entry_date", "actual_exit_date"])):
        a, b = (pd.read_parquet(directory / f"{name}.parquet").sort_values(keys).reset_index(drop=True)
                for directory in (v5, p1))
        same_keys = a[keys].equals(b[keys])
        comparison[name] = {
            "keys_equal": same_keys,
            "equal_excluding_score": a.drop(columns="score").equals(b.drop(columns="score")),
            "score_max_abs_delta": float((a["score"] - b["score"]).abs().max()) if same_keys and len(a) else None,
        }
    comparison["nav"] = pd.read_parquet(v5 / "nav.parquet").equals(pd.read_parquet(p1 / "nav.parquet"))
    return comparison


def replay(inputs: Path, *, start: date = START):
    digest = _checked_inputs(inputs)
    parity = ROOT / "historical_parity.json"
    if not parity.is_file() or json.loads(parity.read_text(encoding="utf-8"))["status"] != "PASS":
        raise IncompleteInputs("先通过历史账本一致性检查")
    calendar = _window_calendar(inputs, start)
    run_root = _run_root(start)
    historical_alpha, historical_heads, historical_panel = original_signal_inputs()
    candidates = pd.read_parquet(inputs / "candidates.parquet")
    candidates = candidates.rename(columns={"trade_date": "signal_date"})
    candidates["signal_date"] = pd.to_datetime(candidates["signal_date"])
    model_root = RESULT_ROOT / "round7" / "models"
    five, ten = score_heads(candidates, model_root)
    gaps = candidates[[*KEYS, "d1_open_gap"]]
    new_alpha = blend_forward(five, ten, gaps)
    new_heads = eligible_forward_heads(five, ten, gaps)
    alpha = pd.concat([historical_alpha, new_alpha], ignore_index=True)
    heads = pd.concat([historical_heads, new_heads], ignore_index=True)
    panel = pd.concat([historical_panel.loc[historical_panel["signal_date"] <= pd.Timestamp(SIGNAL_HISTORY_END)],
                       candidates[[*KEYS, "d1_open_gap", "label_reject_reason"]]], ignore_index=True)
    context = pd.read_parquet(inputs / "context.parquet")
    options = pd.read_parquet(inputs / "option_factors_daily.parquet")
    scores, audit = build_overlays(alpha, heads, panel, context, options, p1_scores(frozen_p1_weights(WEIGHTS_PATH), new_heads))
    ensure_stock_src_on_path()
    from first_board_hermes.fixed_sleeve_backtest import prepare_fixed_sleeve_market

    market = prepare_fixed_sleeve_market(_window_bars(inputs, start))
    equity = []
    files = []
    model_paths = sorted(model_root.glob(f"*/seed*/models/{MODEL_NAME}"))
    models = [file_entry(path, RESULT_ROOT, source="Round 7 frozen 2026 model") for path in model_paths]
    for frame, (_, code, _) in zip(scores, PORTFOLIO, strict=True):
        dest = run_root / "strategies" / code
        frame = _slice(frame, "signal_date", start, END)
        result = _run(frame, market, start, END)
        written = write_backtest_artifacts(result, dest, extra_report={
            "code": code, "fee_schedule": "ROUND7_FLAT_5BP", "inputs_sha256": digest,
            "information_lane": "LEGACY_OPEN_INFORMATION_COMPARISON",
        })
        write_parquet(dest / "signals.parquet", frame)
        equity.append(_metrics(result["nav"], result["trades"], written["report"], calendar))
        for name in ("report.json", "signals.parquet", *(f"{ledger}.parquet" for ledger in LEDGERS)):
            files.append(file_entry(dest / name, run_root, source=code))
        print(f"{code}  {len(result['nav'])} 个交易日  {len(result['trades'])} 笔已完成交易", flush=True)
    manifest = {"status": "COMPLETE", "inputs_sha256": digest, "files": files,
                "models": models, "p1_vs_v5": _p1_comparison(run_root), "metrics": equity,
                "clean_risk_thresholds": audit["clean_risk_thresholds"]}
    if start != START:
        manifest["window"] = [start.isoformat(), END.isoformat()]
        manifest["historical_market_snapshot_fingerprint"] = _snapshot().metadata.fingerprint
    write_json(run_root / "run_manifest.json", manifest)
    verify(inputs, start=start)


def _tables(metrics, same_p1_nav, months=tuple(MONTH_COUNTS)):
    rows = ["| 名称 | 操作/构成 | Sharpe | 年化 | 累计 | MaxDD | 笔数 | 备注 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    month_rows = ["| 名称 | " + " | ".join(months) + " |", "| --- |" + " ---: |" * len(months)]
    for (name, code, composition), row in zip(PORTFOLIO, metrics, strict=True):
        label = f"`{name}`（`{code}`）"
        if name == "baseline_v1":
            label = f"`baseline_v1` / `r7_v1`（`{code}`）"
        if code == "P1_BASE_A099":
            label = f"P1 Nardari（`{code}`）"
        sharpe = "—" if row["sharpe"] is None else f"{row['sharpe']:.3f}"
        note = f"沿用历史同开盘成交口径，期末未平仓 {row['terminal_positions']} 笔"
        if code == "P1_BASE_A099" and same_p1_nav:
            note += "，本期净值与 v5 一致"
        rows.append(f"| {label} | {composition} | {sharpe} | {row['cagr']:+.2%} | {row['total']:+.2%} | {row['max_dd']:.2%} | {row['trades']} | {note} |")
        month_rows.append(f"| {label} | " + " | ".join(f"{row['monthly'][month]:+.2%}" for month in months) + " |")
    return "\n".join([*rows, "", *month_rows, ""])


def _heading(start):
    return f"## {start}至{END}回测\n\n"


def _write_report_section(start, tables):
    path = ROOT / "ROUND27_RESULTS.md"
    existing = path.read_text(encoding="utf-8") if path.is_file() else ""
    if existing.startswith("|"):
        existing = _heading(START) + existing
    heading = _heading(start)
    before, found, section = existing.partition(heading)
    if found:
        _, next_title, after = section.partition("\n## ")
        updated = before + heading + tables + next_title + after
    else:
        updated = (existing.rstrip("\n") + "\n\n" if existing else "") + heading + tables
    write_text(path, updated)


def verify(inputs: Path, *, start: date = START):
    digest = _checked_inputs(inputs)
    run_root = _run_root(start)
    manifest = json.loads((run_root / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "COMPLETE" or manifest["inputs_sha256"] != digest:
        raise IncompleteInputs("结果与当前输入不匹配")
    for entry in manifest["files"]:
        if sha256_file(run_root / entry["path"]) != entry["sha256"]:
            raise IncompleteInputs(f"回测产物哈希校验失败：{entry['path']}")
    calendar = _window_calendar(inputs, start)
    if start != START and (manifest["window"] != [start.isoformat(), END.isoformat()]
                           or manifest["historical_market_snapshot_fingerprint"] != _snapshot().metadata.fingerprint):
        raise IncompleteInputs("回测窗口或历史行情快照与清单不符")
    metrics = []
    for _, code, _ in PORTFOLIO:
        dest = run_root / "strategies" / code
        nav, trades = (pd.read_parquet(dest / f"{name}.parquet") for name in ("nav", "trades"))
        report = json.loads((dest / "report.json").read_text(encoding="utf-8"))
        metrics.append(_metrics(nav, trades, report, calendar))
    if metrics != manifest["metrics"]:
        raise IncompleteInputs("重新汇总账本与回测清单不符")
    if _p1_comparison(run_root) != manifest["p1_vs_v5"]:
        raise IncompleteInputs("P1 与 v5 的账本比较与清单不符")
    months = tuple(MONTH_COUNTS if start == START else YEAR_MONTH_COUNTS)
    _write_report_section(start, _tables(metrics, manifest["p1_vs_v5"]["nav"], months))
