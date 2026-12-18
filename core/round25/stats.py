"""Locked Round 25 comparisons. Only this final stage reads all account results."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from .common import MAN, OUT, PRIV, binding, dump, fingerprint, validate_screen

REF = "V5"
EXTERNAL = {"C_EXT_ONLY", "C_FULL"}
STRESS = ("S1", "S2", "S3", "S4", "S5")
STAT = MAN["statistics"]
HOLD = "locked_holdout"
READY = "V6_CANDIDATE_READY_FOR_REVIEW"
KEEP = "KEEP_BASELINE_V5"
INITIAL = 300_000.0
FEE = "ROUND7_FLAT_5BP"


def nav_series(frame):
    levels = frame.set_index("trade_date", verify_integrity=True).total_asset.astype(float)
    levels.index = pd.to_datetime(levels.index)
    if (
        levels.index.hasnans
        or levels.index.tz is not None
        or not levels.index.is_unique
        or not levels.index.is_monotonic_increasing
        or not levels.index.equals(levels.index.normalize())
        or not np.isfinite(levels).all()
        or (levels <= 0).any()
    ):
        raise ValueError("Expected positive finite NAV and strictly ordered market dates")
    return levels


def window(levels, start, end):
    """For a slice, include the move from the previous close into day one."""
    selected = levels.loc[start:end]
    if len(selected) < 3:
        raise ValueError("Short account window")
    offset = levels.index.get_loc(selected.index[0])
    if offset:
        selected = levels.iloc[offset - 1 : offset + len(selected)]
    initial = float(selected.iloc[0]) if offset else INITIAL
    daily = selected.pct_change(fill_method=None).iloc[1:]
    total = float(selected.iloc[-1]) / initial
    days = (selected.index[-1] - selected.index[0]).days
    scale = daily.std(ddof=1)
    return {
        "start_nav_date": str(selected.index[0].date()),
        "end_date": str(selected.index[-1].date()),
        "n_obs": len(daily),
        "nav_start": initial,
        "nav_end": float(selected.iloc[-1]),
        "total_return": total - 1,
        "cagr": total ** (365.25 / days) - 1,
        "sharpe": float(daily.mean() / scale * math.sqrt(252)) if scale > 0 else None,
        "max_drawdown": float((selected / selected.cummax() - 1).min()),
    }, daily


def dsr(daily, trials, cross_design_std):
    """Bailey & López de Prado, https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf"""
    x = np.asarray(daily, dtype=float)
    if (
        trials < 2
        or len(x) < 4
        or not np.isfinite(x).all()
        or not np.isfinite(cross_design_std)
    ):
        raise ValueError("Invalid DSR sample")
    if x.std(ddof=1) == 0:
        return {"dsr": None, "n_trials": trials}
    sr = x.mean() / x.std(ddof=1)
    asymmetry = skew(x, bias=False)
    pearson = kurtosis(x, fisher=False, bias=False)
    variance = (1 - asymmetry * sr + (pearson - 1) * sr**2 / 4) / (len(x) - 1)
    # Frozen floor under SR = 0. Use the number of attempted tests, without
    # reducing it to account for correlations or removing failed trials.
    sigma = max(cross_design_std, 1 / math.sqrt(len(x) - 1))
    benchmark = sigma * (
        (1 - np.euler_gamma) * norm.isf(1 / trials)
        + np.euler_gamma * norm.isf(math.exp(-1) / trials)
    )
    prob = norm.cdf((sr - benchmark) / math.sqrt(variance)) if variance > 0 else None
    return {
        "dsr": float(prob) if prob is not None else None,
        "n_trials": trials,
        "daily_sr": float(sr),
        "skew": float(asymmetry),
        "pearson_kurtosis": float(pearson),
        "cross_design_std": float(cross_design_std),
        "deflation_std": float(sigma),
        "benchmark_daily_sr": float(benchmark),
    }


def paired(left, right, *, block, draws, seed, **_):
    """Common circular block indices preserve market shocks across both portfolios."""
    if not left.index.equals(right.index):
        raise ValueError("Paired accounts must use identical trading days")
    a, b = np.asarray(left, float), np.asarray(right, float)
    n = len(a)
    if block < 1 or draws < 1 or n < 3 * block or not np.isfinite([a, b]).all():
        raise ValueError("Invalid bootstrap sample")
    rng = np.random.default_rng(seed)
    result = np.empty((draws, 2))

    def sharpe(x):
        sd = x.std(axis=-1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(sd > 0, math.sqrt(252) * x.mean(axis=-1) / sd, np.nan)

    for i in range(0, draws, 128):
        size = min(draws - i, 128)
        starts = rng.integers(0, n, (size, math.ceil(n / block), 1))
        idx = ((starts + np.arange(block)) % n).reshape(size, -1)[:, :n]
        x, y = a[idx], b[idx]
        result[i : i + size, 0] = 252 * (x - y).mean(axis=1)
        result[i : i + size, 1] = sharpe(x) - sharpe(y)
    output = {"n": n, "block": block, "draws": draws, "seed": seed}
    for j, (name, point) in enumerate(
        (
            ("annualized_mean_delta", 252 * (a - b).mean()),
            ("sharpe_delta", sharpe(a) - sharpe(b)),
        )
    ):
        values = result[np.isfinite(result[:, j]), j]
        output[name] = float(point) if np.isfinite(point) else None
        output[f"{name}_valid"] = len(values)
        output[f"{name}_low"] = output[f"{name}_high"] = output[f"{name}_positive_share"] = None
        if len(values):
            lo, hi = np.quantile(values, [0.025, 0.975])
            output[f"{name}_low"] = float(lo)
            output[f"{name}_high"] = float(hi)
            output[f"{name}_positive_share"] = float(np.mean(values > 0))
    return output


def load_registry(table, screen):
    """Read the preregistration and replace batch count placeholders exactly once."""
    table = table.set_index("attempt", verify_integrity=True).copy()
    expected = set(MAN["hypotheses"]) | set(MAN["external_gate"]["groups"])
    expected |= {f"{k}_lambda_{v}" for k in ("M3", "C_FULL") for v in MAN["lambda_grid"]}
    if not expected.issubset(table.index):
        raise ValueError("Incomplete trial register")
    for group in MAN["external_gate"]["groups"]:
        count, passed = screen["counts"][group], screen["passed"][group]
        if type(count) is not int or not isinstance(passed, list) or count < len(passed):
            raise ValueError("Unverified discovery trial count")
        table.loc[group, ["trials", "status"]] = [
            count,
            "PASS" if passed else ("FAIL" if count else "BLOCKED"),
        ]
    n = pd.to_numeric(table["trials"], errors="raise")
    if n.isna().any() or (n < 0).any() or (n % 1 != 0).any():
        raise ValueError("Missing or invalid trial count")
    table["trials"] = n.astype(int)
    planned = [k for k in expected if k != REF and k not in MAN["external_gate"]["groups"]]
    if not (table.loc[planned, "trials"] == 1).all() or table.loc[REF, "trials"] != 0:
        raise ValueError("Unexpected preregistered multiplicities")
    return table, int(n.sum())


def validate_receipt(receipt, code, scenario, nav_sha256, expected):
    hooks = {"S1": {"buy_extra_slippage_bps": 10}, "S2": {"buy_extra_slippage_bps": 20}}
    if (
        receipt.get("binding") != expected
        or not expected
        or receipt.get("code") != code
        or receipt.get("scenario") != scenario
        or receipt.get("nav_sha256") != nav_sha256
        or receipt.get("fee_schedule") != FEE
        or (receipt.get("validation_hooks") or {}) != hooks.get(scenario, {})
    ):
        raise ValueError(f"Account identity or fee mismatch in {code}/{scenario}")
    signature = receipt.get("sha256_top2", "")
    if (
        not isinstance(signature, str)
        or len(signature) != 64
        or set(signature) - set("0123456789abcdef")
    ):
        raise ValueError(f"Missing selection fingerprint in {code}/{scenario}")


def load_accounts(codes):
    data, evidence = {}, []
    reference = None
    identities = {}
    for code in codes:
        mode = "anchor" if code == REF else ("external" if code in EXTERNAL else "internal")
        if mode not in identities:
            identities[mode] = binding(mode)
        for scenario in MAN["scenarios"]:
            directory = PRIV / "accounts" / code / scenario
            source, receipt_path = directory / "nav.parquet", directory / "summary.json"
            receipt = json.loads(receipt_path.read_text())
            digest = fingerprint(source)
            validate_receipt(receipt, code, scenario, digest, identities[mode])
            levels = nav_series(pd.read_parquet(source, columns=["trade_date", "total_asset"]))
            start, end = MAN["periods"]["outer"]
            levels = levels.loc[start:end]
            if reference is None:
                reference = levels.index
                if code != REF or scenario != "S0" or reference[-1] != pd.Timestamp(end):
                    raise ValueError("Missing reference or incomplete account horizon")
            if not levels.index.equals(reference):
                raise ValueError(f"Trading dates differ in {code}/{scenario}")
            evidence.append(
                {
                    "code": code,
                    "scenario": scenario,
                    **identities[mode],
                    "nav_sha256": digest,
                    "summary_sha256": fingerprint(receipt_path),
                    "sha256_top2": receipt.get("sha256_top2"),
                    "completed_trades": int(receipt["completed_trades"]),
                }
            )
            data[code, scenario] = levels
    return data, pd.DataFrame(evidence)


def check_anchor(obs, receipt):
    for key in ("sharpe", "max_drawdown", "cagr", "nav_end"):
        tol = 0.01 if key == "nav_end" else 1e-9
        if not math.isclose(obs[key], MAN["baseline"][key], rel_tol=0, abs_tol=tol):
            raise ValueError(f"Reference mismatch in {key}")
    if receipt["completed_trades"] != 1107 or obs["n_obs"] != 2075:
        raise ValueError("Reference trading or return counts changed")


def improves(candidate, base):
    return all(
        candidate[k] is not None and base[k] is not None and candidate[k] > base[k]
        for k in ("sharpe", "cagr")
    )


def check_gate_config(contract):
    rules = {
        "id": STAT["gate"],
        "delta_cagr_min_abs": STAT["min_cagr_gain"],
        "delta_sharpe_min": STAT["min_sharpe_gain"],
        "nav_rel_min": STAT["min_nav_relative_gain"],
        "maxdd_worse_max_abs": STAT["max_drawdown_slack"],
        "v5_nav": MAN["baseline"]["nav_end"],
        "top1_or_top2_change_gt_0": True,
        "fee_corrected_direction_holds": True,
        "not_only_2024_or_2025": True,
    }
    if any(contract.get(k) != v for k, v in rules.items()):
        raise ValueError("Historical contract thresholds changed")


def economic_gate(obs, *, top_changed, fee_same_direction, not_only_year):
    from core.round22_3.contract import ECONOMIC_MATERIALITY, material_vs_v5

    check_gate_config(ECONOMIC_MATERIALITY)
    result = material_vs_v5(
        obs,
        top_changed=top_changed,
        fee_same_direction=fee_same_direction,
        not_only_year=not_only_year,
    )
    ref = MAN["baseline"]
    diffs = {
        "delta_cagr": obs["cagr"] - ref["cagr"],
        "delta_sharpe": obs["sharpe"] - ref["sharpe"],
        "delta_maxdd": obs["max_drawdown"] - ref["max_drawdown"],
        "nav_rel": abs(obs["nav_end"] - ref["nav_end"]) / ref["nav_end"],
    }
    flags = {
        "delta_cagr_ok": diffs["delta_cagr"] >= STAT["min_cagr_gain"],
        "delta_sharpe_ok": diffs["delta_sharpe"] >= STAT["min_sharpe_gain"],
        "nav_rel_ok": diffs["nav_rel"] >= STAT["min_nav_relative_gain"],
        "maxdd_ok": diffs["delta_maxdd"] >= -STAT["max_drawdown_slack"],
        "top_changed_ok": bool(top_changed),
        "fee_direction_ok": bool(fee_same_direction),
        "not_only_2024_or_2025": bool(not_only_year),
    }
    if (
        flags != result["flags"]
        or result["economically_material"] != all(flags.values())
        or result["gate_id"] != STAT["gate"]
        or any(
            not math.isclose(result[k], v, abs_tol=1e-13, rel_tol=0.0) for k, v in diffs.items()
        )
    ):
        raise ValueError("Independent economic check disagrees")
    return result


def replacements(codes, evidence):
    from .accounts import replacement_audit

    events = (
        pd.read_parquet(PRIV / "market.parquet")
        .reset_index()
        .rename(columns={"trade_date": "signal_date"})
    )
    rows = []
    for code in codes:
        audit = replacement_audit(
            pd.read_parquet(PRIV / "overlays" / (code + ".parquet")), events
        )
        row = evidence[(evidence.code == code) & (evidence.scenario == "S3R")]
        if row.sha256_top2.item() != audit["selection_sha256"]:
            raise ValueError("Replacement slots do not match executed account")
        rows.append({"code": code, **audit})
    return pd.DataFrame(rows)


def verdicts(code, metrics, top_hashes, probability, controls_ok, gate):
    full = {s: metrics[code, s, "outer"] for s in MAN["scenarios"]}
    ref = {s: metrics[REF, s, "outer"] for s in MAN["scenarios"]}
    for name in (code, REF):
        if not top_hashes[name]:
            raise ValueError(f"Missing Top2 evidence for {name}")
    stress = {
        s: improves(full[s], ref[s])
        and full[s]["max_drawdown"] >= ref[s]["max_drawdown"] - STAT["max_drawdown_slack"]
        for s in STRESS
    }
    econ = gate(
        full["S0"],
        top_changed=top_hashes[code] != top_hashes[REF],
        fee_same_direction=all(improves(full[s], ref[s]) for s in ("S1", "S2")),
        not_only_year=full["S0"]["outside_gain"] > ref["S0"]["outside_gain"],
    )
    if econ["gate_id"] != STAT["gate"]:
        raise ValueError("Economic gate changed")
    tests = {
        "economic": bool(econ["economically_material"]),
        "holdout": improves(metrics[code, "S0", HOLD], metrics[REF, "S0", HOLD]),
        "dsr": probability is not None and probability >= STAT["dsr_min"],
        "stress": all(stress.values()),
        "integrity": bool(controls_ok),
    }
    failed = [k for k, v in tests.items() if not v]
    details = {
        "code": code,
        **{k: v for k, v in econ.items() if k != "flags"},
        **econ["flags"],
        **{f"{s}_pass": ok for s, ok in stress.items()},
    }
    return {
        "code": code,
        "status": "FAIL" if failed else "PASS",
        "failed": failed,
        "failed_stress": [s for s, ok in stress.items() if not ok],
        "gates": tests,
    }, details


def calculate(codes, data, evidence, trials, controls_ok, gate):
    """Compute the single terminal evaluation for all admitted designs."""
    metrics, returns, years = {}, {}, []
    for (code, scenario), levels in data.items():
        for period, bounds in MAN["periods"].items():
            obs, daily = window(levels, *bounds)
            if period == "outer":
                outside = daily[~daily.index.year.isin([2024, 2025])]
                obs["outside_gain"] = float((1 + outside).prod() - 1)
                for year, group in daily.groupby(daily.index.year):
                    years.append(
                        {
                            "code": code,
                            "scenario": scenario,
                            "year": year,
                            "daily_returns": len(group),
                            "return": float((1 + group).prod() - 1),
                        }
                    )
            metrics[code, scenario, period] = obs
            if scenario == "S0":
                returns[code, period] = daily

    receipts = evidence[evidence.scenario.eq("S0")].set_index("code", verify_integrity=True)
    check_anchor(metrics[REF, "S0", "outer"], receipts.loc[REF])
    top_hashes = receipts.sha256_top2.to_dict()
    if any(pd.isna(v) for v in top_hashes.values()):
        raise ValueError("Invalid Top2 evidence")
    # All fitted S0 designs are eligible for dispersion estimation. Scenarios
    # and the locked control did not compete for promotion.
    daily_srs = [
        metrics[code, "S0", "outer"]["sharpe"] / math.sqrt(252)
        for code in codes
        if code != REF and metrics[code, "S0", "outer"]["sharpe"] is not None
    ]
    dispersion = float(np.std(daily_srs, ddof=1)) if len(daily_srs) >= 2 else 0.0
    boot, summary, gates, rankings, decisions = [], [], [], [], {}
    for code in MAN["hypotheses"]:
        if code not in codes:
            summary.append({"code": code, "status": "BLOCKED", "reason": "NO_EXTERNAL_PASS"})
            decisions[code] = {"status": "BLOCKED", "failed": ["NO_EXTERNAL_PASS"]}
            continue
        full, hold = metrics[code, "S0", "outer"], metrics[code, "S0", HOLD]
        shrink = dsr(returns[code, "outer"], trials, dispersion)
        rankings.append({"code": code, **shrink})
        result = {"code": code, "status": "REFERENCE", "failed": [], "gates": {}}
        if code != REF:
            result, audit = verdicts(
                code, metrics, top_hashes, shrink["dsr"], controls_ok, gate
            )
            gates.append(audit)
            for period in ("outer", HOLD):
                samp = paired(
                    returns[code, period], returns[REF, period], **STAT["paired_bootstrap"]
                )
                boot.append({"code": code, "period": period, **samp})
        decisions[code] = result
        row = {
            "code": code,
            "status": result["status"],
            "reason": "|".join(result["failed"]),
            "sharpe": full["sharpe"],
            "cagr": full["cagr"],
            "max_drawdown": full["max_drawdown"],
            "nav_end": full["nav_end"],
            "completed_trades": int(receipts.at[code, "completed_trades"]),
            "holdout_sharpe": hold["sharpe"],
            "holdout_cagr": hold["cagr"],
            "holdout_max_drawdown": hold["max_drawdown"],
            **{f"{s}_sharpe": metrics[code, s, "outer"]["sharpe"] for s in (*STRESS, "S3R")},
            "dsr": shrink["dsr"],
            **{f"{k}_pass": ok for k, ok in result["gates"].items()},
        }
        summary.append(row)
    scenarios = []
    for (code, scenario, period), obs in metrics.items():
        ref = metrics[REF, scenario, period]
        changes = {
            "delta_" + k: obs[k] - ref[k] if obs[k] is not None and ref[k] is not None else None
            for k in ("sharpe", "cagr", "max_drawdown")
        }
        scenarios.append(
            {"code": code, "scenario": scenario, "period": period, **obs, **changes}
        )
    tables = {
        "candidate_summary": pd.DataFrame(summary),
        "economic_gates": pd.DataFrame(gates),
        "execution_stress": pd.DataFrame(scenarios),
        "paired_bootstrap": pd.DataFrame(boot),
        "yearly_performance": pd.DataFrame(years),
        "deflated_sharpe": pd.DataFrame(rankings),
        "account_evidence": evidence,
    }
    return tables, decisions


def update_registry(registry, decisions):
    registry = registry.copy()
    for code, item in decisions.items():
        registry.loc[code, "status"] = "PASS" if code == REF else item["status"]
    for k in ("M3", "C_FULL"):
        status = "BLOCKED" if decisions[k]["status"] == "BLOCKED" else "PASS"
        for v in MAN["lambda_grid"]:
            registry.loc[f"{k}_lambda_{v}", "status"] = status
    if not set(registry.status).issubset({"PASS", "FAIL", "BLOCKED"}):
        raise ValueError("Unresolved registry entries")
    return registry.reset_index()


def decision_record(decisions, trials, controls_ok):
    ready = [k for k, item in decisions.items() if k != REF and item["status"] == "PASS"]
    return {
        "decision": READY if ready and controls_ok else KEEP,
        "baseline": "baseline_v5=R16_O01",
        "PRODUCTION_CONFIG_CHANGED": False,
        "AUTO_PROMOTE": False,
        "integrity_pass": controls_ok,
        "ready_for_review": ready if controls_ok else [],
        "n_trials": trials,
        "gate_id": STAT["gate"],
        "dsr_min": STAT["dsr_min"],
        "candidates": decisions,
    }


def markdown(tables, decision, screen):
    summary = tables["candidate_summary"]
    count = summary.status.value_counts()
    attempts = int(count.get("PASS", 0) + count.get("FAIL", 0))
    passing = int(count.get("PASS", 0))
    blocked = int(count.get("BLOCKED", 0))
    details = decision["candidates"]
    phase_names = {
        "economic": "经济门",
        "holdout": "留出期",
        "dsr": "DSR",
        "stress": "压力",
        "integrity": "校验",
        "NO_EXTERNAL_PASS": "无外部信号入选",
    }

    def fmt(x, style=".3f"):
        return "—" if pd.isna(x) else format(x, style)

    names = "、".join(decision["ready_for_review"])
    active = "、".join(summary.loc[summary.status.eq("BLOCKED"), "code"])
    report = [
        "# Round 25 研究报告",
        "",
        (
            f"**{decision['decision']}**。本轮完成 {attempts} 个候选与 1 个冻结对照的原生账户回测，"
            f"{passing} 个候选通过全部条件，{blocked} 个受阻。生产配置与基线均保持不变。"
        ),
        "",
    ]
    if names:
        report.extend([f"符合人工复核条件的候选为 {names}。", ""])
    if active:
        report.extend([f"{active} 缺少通过开发期筛选的外部信号，未运行替代或重复账户。", ""])
    report.extend(
        [
            "## 核心结果",
            "",
            "S3、S4 列为全历史压力 Sharpe。收益和回撤为百分数。表内数字四舍五入，全部判定使用原始精度。",
            "",
            "| 方案 | Sharpe | CAGR | MaxDD | 留出 Sharpe | 留出 CAGR | S3 | S4 | DSR | 经济门 | 裁决 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for x in summary.itertuples():
        gate = (
            "—"
            if x.status in ("REFERENCE", "BLOCKED")
            else ("通过" if x.economic_pass else "未过")
        )
        report.append(
            f"| {x.code} | {fmt(x.sharpe)} | {fmt(x.cagr, '.2%')} | {fmt(x.max_drawdown, '.2%')} | "
            f"{fmt(x.holdout_sharpe)} | {fmt(x.holdout_cagr, '.2%')} | {fmt(x.S3_sharpe)} | "
            f"{fmt(x.S4_sharpe)} | {fmt(x.dsr, '.4f')} | {gate} | {x.status} |"
        )
    report.extend(
        [
            "",
            "## 增量与不确定性",
            "",
            (
                "下表按 S0 同日净收益成对比较。使用 20 个交易日的循环块，固定种子 25017 重抽 5,000 次。"
                "区间是逐方案的 95% 百分位区间，未对区间作联合校正，只作诊断，不参与晋级。年化均值差见 [配对结果](paired_bootstrap.csv)。"
            ),
            "",
            "| 方案 | 全历史 ΔSharpe [95%] | 留出 ΔSharpe [95%] | 未过条件 | S1–S5 未过情景 |",
            "|---|---:|---:|---|---|",
        ]
    )
    boot = tables["paired_bootstrap"].set_index(["code", "period"])

    def interval(code, period):
        if (code, period) not in boot.index:
            return "—"
        r = boot.loc[code, period]
        return (
            f"{fmt(r.sharpe_delta)} [{fmt(r.get('sharpe_delta_low'))}, "
            f"{fmt(r.get('sharpe_delta_high'))}]"
        )

    for code, item in details.items():
        if code == REF:
            continue
        failures = "、".join(phase_names[k] for k in item["failed"]) or "无"
        scenarios = "、".join(item.get("failed_stress", [])) or "—"
        report.append(
            f"| {code} | {interval(code, 'outer')} | {interval(code, HOLD)} | {failures} | {scenarios} |"
        )
    base = summary[summary.code.eq(REF)].iloc[0]
    comparable = summary[summary.status.isin(["PASS", "FAIL"])]
    positive = int((comparable.sharpe > base.sharpe).sum())
    held = int(
        (
            (comparable.holdout_sharpe > base.holdout_sharpe)
            & (comparable.holdout_cagr > base.holdout_cagr)
        ).sum()
    )
    ci = tables["paired_bootstrap"].pivot(
        index="code", columns="period", values="sharpe_delta_low"
    )
    both_ci = int(ci[["outer", HOLD]].gt(0).all(axis=1).sum())
    stress = tables["execution_stress"].set_index(["code", "scenario", "period"])
    limited = stress.loc[REF, "S4", "outer"]
    blocked_open = stress.loc[REF, "S3", "outer"]
    replaced = stress.loc[REF, "S3R", "outer"]
    report.extend(
        [
            "",
            (
                f"共有 {positive} 个方案的全历史 Sharpe 超过对照，{held} 个方案的留出期 Sharpe 和 CAGR 同时提高。"
                f"两个时期 ΔSharpe 区间下界均大于零的方案有 {both_ci} 个。两个时期样本重叠，不能将它们视为独立验证。"
            ),
            "",
            "## 如何理解高开风险",
            "",
            (
                f"基准在 S4 下的 Sharpe 从 {fmt(base.sharpe)} 变为 {fmt(limited.sharpe)}，"
                f"CAGR 从 {fmt(base.cagr, '.2%')} 变为 {fmt(limited.cagr, '.2%')}，"
                f"最大回撤从 {fmt(base.max_drawdown, '.2%')} 变为 {fmt(limited.max_drawdown, '.2%')}。"
                "该情景同时改变了资金敞口和现金占比，不能仅凭 Sharpe 的变化认定高开标的平均收益为负。"
                f"开盘涨停不替补与顺位替补时，基准 Sharpe 分别为 {fmt(blocked_open.sharpe)} 和 {fmt(replaced.sharpe)}。"
                "替补会改变所选标的及仓位，因此只用于诊断。"
            ),
            "",
            "## 实验口径与局限",
            "",
            (
                "1. **时间与成交。** 2018 年至 2026-07-24 按年走步，训练只使用前三年已成熟的标签。"
                "2024-01-01 起锁定的留出切片保留前一交易日净值，跨期持仓不清零。留出只对本轮决策冻结，历史基准研究已观察这些年份。"
                "沿用历史信号截止日 2026-06-01，此后 38 个交易日无新增信号。对照最后买入、最后卖出及最后净值变化分别发生在 6 月 2 日、6 月 9 日和 6 月 9 日。"
                "7 月 24 日是盯市终点。开盘跳空与开盘成交共用同一时点，实盘可实现性仍待验证。"
            ),
            (
                "2. **特征与模型。** A 组逐项比较竞争地位、滞后情绪、高开背离及三组并集。B 组逐项比较五种子抽样、"
                "可交易清洗、1.5 年半衰期、非对称回归、异构融合及大面概率惩罚。"
                "每年只根据上一年下半年的已实现效用选择惩罚系数与模型，详见 [内折选择](inner_selection.csv) 和 [预注册](frozen_manifest.json)。"
            ),
            (
                f"3. **外部筛选。** 结构组共登记 {screen['counts']['structure']} 次尝试，"
                f"{len(screen['passed']['structure'])} 项通过。避险组共登记 {screen['counts']['risk']} 次尝试，"
                f"{len(screen['passed']['risk'])} 项通过。仅用截至 2023 年末的可成交样本，要求相对 14 列的最大绝对平均日相关低于 0.50、"
                "残差 RankIC 为正、年度正号率至少 75%、Top2 净收益增量为正。每组通过者等权合成为一个分位信号。"
                "OOF 分位分数与收益率单位不同，直接相减得到的残差只作预注册筛选，不能证明统计正交。"
                "外部信号的 2018–2023 年覆盖发现期，仅作描述。入选后才允许在其后检验。"
            ),
            (
                "4. **经济门与压力。** 沿用 [R21.3 经济门明细](economic_gates.csv)，"
                "要求 CAGR 增量至少 1 个百分点、Sharpe 增量至少 0.05、期末资产相对变化至少 1%、前二名发生变化、回撤恶化不超过 2 个百分点。"
                "买入额外滑点 10 和 20 bp 后方向仍须为正，剔除 2024 和 2025 后复合收益仍须领先。"
                "S3 剔除开盘涨停，S4 跳空至少 7% 时仅成交一半，S5 跳空至少 9% 时放弃成交。"
                "每项 S1–S5 均对照同情景的 Sharpe、CAGR 和回撤。S3R 顺位替补只作诊断。见 [情景明细](execution_stress.csv) 和 [逐年收益](yearly_performance.csv)。"
            ),
            (
                f"5. **多重检验。** M = {decision['n_trials']}，包含受阻方案、内折系数网格和两批发现尝试（含失败）。"
                "生成尝试按逻辑提案及修复计数，包含未交付项。交付后的逐份核验、对照与预定压力情景不重复计数。按 [Bailey 与 López de Prado 的 DSR](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf) "
                "使用日 Sharpe、偏度及 Pearson 峰度，跨已运行候选的日 Sharpe 标准差下限为 1/√(T−1)。"
                "使用登记总数近似独立试验数，相关方案可能使调整偏保守。DSR ≥ 0.95 为预注册条件。"
                "它衡量策略相对于多重尝试门槛的绝对表现，不能单独证明相对 V5 的增量。"
                "见 [登记表](multiple_testing_registry.csv) 和 [DSR 参数](deflated_sharpe.csv)。"
                "登记表中，内折参数行的 PASS 仅代表已评估，外部批次行的 PASS 只说明有信号通过初筛。"
                "只有候选方案行的 PASS 代表满足全部复核条件。"
            ),
            (
                "6. **执行与校验。** 沿用 ROUND7_FLAT_5BP、B03、O01 和原生账户。"
                f"本轮 [防泄漏回归测试](controls.json) {'通过' if decision['integrity_pass'] else '未通过'}。"
                "行顺序、缺失与置换对照用于识别数据处理错误，无法保证全部输入在历史时点均可获得。"
            ),
        ]
    )
    annual = tables["yearly_performance"]
    year_rows = annual[annual.scenario == "S0"].pivot(
        index="code", columns="year", values="return"
    )
    report.extend(
        [
            "",
            "## 逐年比较",
            "",
            "本表取自原生账户 S0，每年以当年每日净收益连乘。基准行给出收益率，其他行给出与基准的收益率差，单位为百分点。2026 年截至 7 月 24 日。仅供观察跨年稳定性。",
            "",
            "| 方案 | " + " | ".join(str(y) for y in year_rows.columns) + " |",
            "|---|" + "---:|" * len(year_rows.columns),
        ]
    )
    for row in summary.itertuples():
        if row.code not in year_rows.index:
            continue
        values = year_rows.loc[row.code]
        labels = (
            [f"{v:.1%}" for v in values]
            if row.code == REF
            else [f"{100 * v:+.1f}" for v in values - year_rows.loc[REF]]
        )
        report.append(f"| {row.code} | " + " | ".join(labels) + " |")
    brief = [
        "# Round 25 最终裁决",
        "",
        f"**{decision['decision']}**",
        "",
        f"{attempts} 个有效候选与冻结对照完成比较，{blocked} 个候选受阻，{passing} 个通过全部复核条件。",
        f"建议人工复核 {names}。" if names else "维持 baseline_v5（R16_O01）。",
        "生产配置保持不变，未自动升级。",
        "",
        "[候选统计与否决原因](ROUND25_RESEARCH_REPORT.md) · [机器可读裁决](decision.json)",
    ]
    return "\n".join(report) + "\n", "\n".join(brief) + "\n"


def main():
    screen = validate_screen()
    controls = json.loads((OUT / "controls.json").read_text())
    controls_ok = controls["passed"] is True
    registry_path = OUT / "multiple_testing_registry.csv"
    registry, trials = load_registry(pd.read_csv(registry_path), screen)
    active = any(screen["passed"][g] for g in MAN["external_gate"]["groups"])
    codes = [k for k in MAN["hypotheses"] if k not in EXTERNAL or active]
    detail = pd.read_csv(OUT / "control_detail.csv").set_index(
        ["code", "year"], verify_integrity=True
    )
    expected = pd.MultiIndex.from_product([codes, range(2018, 2024)])
    checks = [
        "ALLNAN",
        "SHUFFLE",
        "within_session_permutation",
        "target_perturbation",
        "shared_required_guard",
        "test_only_injection",
        "inner_null_invariance",
    ]
    controls_ok = bool(
        controls_ok
        and len(detail) == len(expected) == controls["n_design_years"]
        and detail.reindex(expected)[checks].eq("PASS").all().all()
    )
    data, evidence = load_accounts(codes)
    tables, decisions = calculate(codes, data, evidence, trials, controls_ok, economic_gate)
    tables["replacement_diagnostics"] = replacements(codes, evidence)
    registry.loc[["CHECK_RECEIPTS", "CHECK_REPLACEMENT", "CHECK_ECONOMIC"], "status"] = "PASS"
    record = decision_record(decisions, trials, controls_ok)
    report, brief = markdown(tables, record, screen)
    from .diagnostics import notes

    rep = tables["replacement_diagnostics"].set_index("code").loc[REF]
    report += (
        "\n## 顺位替补的成交约束\n\n"
        "S3R 沿用历史口径，只剔除原先前两名中的开盘涨停标的。替补进入名单后不再递归剔除，最终是否成交仍由执行器判断。"
        f"基准出现 {rep.replacement_count} 个替补名额，其中 {rep.opening_limit} 个开盘涨停，"
        f"{rep.ineligible_or_unknown} 个不满足研究可交易条件或状态未知，其中 {rep.positive_weight_ineligible_or_unknown} 个仓位系数为正。"
        "这些是意向名额，不代表实际成交。见 [各账户替补诊断](replacement_diagnostics.csv)。\n"
    )
    folds = pd.read_csv(OUT / "fold_audit.csv")
    internal = folds[folds["mode"] == "internal"]
    equal_rows = internal.train_rows.eq(internal.kept_train_rows)
    evidence_by_key = evidence.set_index(["code", "scenario"])
    if equal_rows.all():
        for field in ("sha256_top2", "nav_sha256"):
            if not evidence_by_key.loc["B_BAG", field].equals(
                evidence_by_key.loc["B_CLEAN", field]
            ):
                raise ValueError("Identical training sets produced different selections or NAV")
        report += (
            "\n## 训练清洗的实际影响\n\n"
            f"两个原始预测头在内外折合计 {len(internal)} 次拟合中，"
            "要求原始特征与成熟标签齐全并保留有效排序组后，进一步要求开盘可交易没有减少任何训练行。"
            "因此 B_BAG 和 B_CLEAN 的七种情景均得到完全相同的前二名与净值指纹。"
            "该对照无法识别清洗的独立效应。两种预注册方案仍分别计入尝试数。"
            "详见 [训练行数](fold_audit.csv) 和 [账户凭据](account_evidence.csv)。\n"
        )
    report += notes(screen)
    tables["multiple_testing_registry"] = update_registry(registry, decisions)
    for name, frame in tables.items():
        frame.to_csv(OUT / (name + ".csv"), index=False)
    (OUT / "ROUND25_RESEARCH_REPORT.md").write_text(report)
    (OUT / "FINAL_DECISION.md").write_text(brief)
    record["sha256"] = {
        p.name: fingerprint(p)
        for p in sorted(OUT.glob("*"))
        if p.is_file() and p.name != "decision.json" and p.suffix in (".csv", ".json", ".md")
    }
    dump(OUT / "decision.json", record)
    print(record["decision"], record["ready_for_review"], "M =", trials)
