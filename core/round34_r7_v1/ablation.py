"""Native paired accounts for feature removal and delayed opening execution."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd

from coalpha.fitness import moving_block_ci
from coalpha.state import freeze
from core.round27.io import write_json
from core.round30_r7_v1 import accounts as native
from core.round30_r7_v1.baseline import SIG, apply_state, fuse, read
from core.round30_r7_v1.contract import S0, digest
from core.round34_r7_v1 import accounts, baseline
from core.round7.contract import FIVE_HEAD, TEN_HEAD
from core.stock_readonly import sha256_file

PERIODS = {
    "selection": ("2022-01-01", "2023-12-31"),
    "historical_check": ("2024-01-01", "2025-12-31"),
    "extension": ("2026-01-01", "2026-11-30"),
}
FAMILIES = {
    "liquidity": ("g0_amount_log", "g0_amt_vs_5", "fb_last30_amount_ratio", "h1_last15m_volume_ratio"),
    "order_flow": ("h1_consistent_buy_ratio", "h4_large_net_to_turnover", "h4_retail_net_to_turnover"),
    "first_board": ("fb_close_seal_streak_norm", "h5_last_first_limit_value_change_sym", "ind_seal_rate_excess"),
    "price_history": ("g_prim_px_vol_corr", "g1_ret_5", "g3_days_since_limit"),
}
DELAYED = "R34_E0_DELAYED_ONE_SESSION"


def variants():
    for head in (FIVE_HEAD, TEN_HEAD):
        for field in head.features:
            yield head, f"{head.name}_drop_{field}", (field,)
        for family, fields in FAMILIES.items():
            yield head, f"{head.name}_drop_family_{family}", tuple(f for f in fields if f in head.features)


def delay_signals(signals, calendar):
    if not signals.signal_date.isin(calendar).all():
        raise ValueError("Original signal dates must belong to the exchange calendar")
    following = pd.Series(calendar[1:], index=calendar[:-1])
    return signals.assign(signal_date=signals.signal_date.map(following)).dropna(subset=["signal_date"])


def _fit_variant(repo, workspace, task):
    head, code, fields = task
    retained = [field for field in head.features if field not in fields]
    scores, models = accounts.refit_head(repo, workspace, head, retained, {}, code, 2022, 2026)
    write_json(workspace / "model_receipts" / f"{code}.json", models)
    return code, head.name, scores, digest(models)


def _record(workspace, stage, code):
    folder = workspace / stage / "books" / S0
    base, case = folder / baseline.E0, folder / code
    a, b = (pd.read_parquet(path / "nav.parquet", columns=["trade_date", "daily_return"]) for path in (base, case))
    pd.testing.assert_series_equal(a.trade_date, b.trade_date)
    paired = b.daily_return - a.daily_return
    original, candidate = (read(path / "summary.json") for path in (base, case))
    return {
        "terminal_nav": candidate["terminal_nav"], "e0_terminal_nav": original["terminal_nav"],
        "delta_cny": candidate["terminal_nav"] - original["terminal_nav"],
        "daily_return_delta_ci95": moving_block_ci(paired, size=20, draws=2000, seed=34),
        "trades": candidate["completed_trades"],
    }


def run(repo, root, workspace, workers, resume):
    baseline.require_parity(root)
    original = root / "private/strategies" / baseline.E0
    identity = read(root / "audit/baseline_signal_manifest.json")
    inherited = read(root / "audit/inherited_data.json")
    design = [(h.name, code, fields) for h, code, fields in variants()]
    freeze(workspace / "design.json", {"baseline": identity, "periods": PERIODS, "fee": S0,
                                       "initial_cny": 300000, "removed_features": design,
                                       "daily_risk": "fixed E0", "opening_sensitivity": "one exchange session later",
                                       "implementation_sha256": sha256_file(Path(__file__))})
    if not (workspace / "data").exists():
        (workspace / "data").symlink_to((root / "data").resolve(), target_is_directory=True)
    if (workspace / "data").resolve() != (root / "data").resolve():
        raise ValueError("Ablation data do not point to the verified baseline")
    first_year = pd.Timestamp(PERIODS["selection"][0])
    scores = {head.name: pd.read_parquet(root / "private/scopes" / f"{head.name}_base.parquet",
                                       filters=[("signal_date", ">=", first_year)])
              for head in (FIVE_HEAD, TEN_HEAD)}
    gaps = pd.read_parquet(root / "data/risk_panel.parquet", columns=[*SIG, "d1_open_gap"])
    risk = pd.read_parquet(original / "daily_risk.parquet")
    original_signals = pd.read_parquet(original / "signals.parquet")
    plans = {baseline.E0: (original_signals, identity)}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for code, head, predictions, models in pool.map(partial(_fit_variant, repo, workspace), variants()):
            heads = scores | {head: predictions}
            fused = apply_state(fuse(heads["five"], heads["ten"], gaps), risk)
            plans[code] = (fused, identity | {"model_identity": models})
    native.setup_market(root, inherited)
    stages = native.STAGES
    results = []
    try:
        for stage, bounds in PERIODS.items():
            name = f"ablation_{stage}"
            native.STAGES = stages | {name: bounds}
            signals = original_signals.loc[original_signals.signal_date.between(*bounds)]
            delayed = delay_signals(signals, native.MARKET.calendar)
            scoped = plans | {DELAYED: (delayed, identity | {"timing": "one_exchange_session_later"})}
            accounts.run_stage(workspace, name, scoped, workers, resume, fees=(S0,))
            results.extend({"period": stage, "head": head, "variant": code, "removed_features": list(fields),
                            **_record(workspace, name, code)} for head, code, fields in [*design, ("both", DELAYED, ())])
            write_json(workspace / "results.json", results)
    finally:
        native.STAGES = stages
    return results
