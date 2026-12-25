"""Original U1 Stock account adapter, restricted to the development clock.

The order, fee and fill functions are those of the frozen parent study.
Only the live process receives its original policy. No executor file is modified.
"""

from common import TOP, DEP, FIRST, END, V, KEYS, parquet, check, load_spec
import sys

sys.path.insert(0, str(DEP))
sys.path.insert(1, str(TOP))
import time, json, inspect, hashlib, functools
from dataclasses import replace, asdict
import pandas as pd, numpy as np
from core import local_executor as ex
import first_board_hermes.fixed_sleeve_backtest as fs
import zyquant_stock_costs as policy

E = policy.execution()
policy.validate(E)
cfg = replace(
    ex.round7_fixed_sleeve_config(), top_k=3, rank_name_budget_nav_fractions=(0.4 / 3,) * 3
)
cfg = replace(
    cfg,
    costs=replace(
        cfg.costs,
        slippage_bps=E["slippage_bps"],
        commission_bps=E["commission_bps"],
        transfer_fee_bps=E["cost_overrides"]["stock"]["transfer_fee_bps"],
        sell_tax_bps=E["stock_sell_tax_bps"],
    ),
)
assert (
    cfg.initial_cash == 300000
    and cfg.exit_mode == "close_from_d2"
    and cfg.market_up_ratio_min is None
    and cfg.minimum_score is None
    and cfg.market_up_ratio_full_allocation_min is None
)


def dump(p, x):
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(x, allow_nan=False, ensure_ascii=False))
    t.replace(p)


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def init():
    global P, days, market, ids, starts, daycodes
    spec = load_spec()
    policy.validate(spec["execution"])
    check(
        sha(ex.__file__) == "31d22099578069dbf8f4378cd4738624942c12ae2c99089cbe1d29c6a723eeed",
        "local executor",
    )
    check(
        sha(fs.__file__) == "b97e9bb3756c50c93eb8380699c82341f6f11baef550b7f41ba4b77295432a93",
        "engine version",
    )
    P = parquet(V / "base.parquet", KEYS, FIRST).rename(columns={"trade_date": "signal_date"})
    bars = parquet(V / "market.parquet", start=FIRST)
    cal = pd.DatetimeIndex(bars.trade_date.unique())
    days = list(cal)
    check(
        len(cal) == 1457 and days[-1] == END and P.signal_date.max() == days[-2],
        "development horizon",
    )
    market = fs.PreparedFixedSleeveMarket(bars, cal, None, fs._market_up_ratio(bars), {}, 5)
    codes = bars.instrument_id.unique()
    ci = {c: i for i, c in enumerate(codes)}
    di = dict(zip(days, range(len(days))))
    mat = np.full((len(days), len(ci)), -1, dtype="i")
    mat[cal.get_indexer(bars.trade_date), pd.Index(codes).get_indexer(bars.instrument_id)] = (
        np.arange(len(bars), dtype="i")
    )
    fields = {c: bars[c].to_numpy() for c in bars if c not in ["trade_date", "instrument_id"]}

    @functools.lru_cache(40000)
    def row(_, day, code):
        if code not in ci:
            return None
        i = mat[di[day], ci[code]]
        return {c: v[i] for c, v in fields.items()} if i >= 0 else None

    fs._market_row = row
    ids = P.instrument_id.to_numpy()
    daycodes = cal.get_indexer(P.signal_date)
    starts = np.r_[0, np.where(np.diff(daycodes))[0] + 1]
    assert (
        np.array_equal(daycodes[starts], np.arange(len(days) - 1))
        and np.diff(np.r_[starts, len(P)]).min() >= 3
    )
    fs._fee_floor = E["minimum_commission"]
    for name in ["_open_cohort", "_close_position"]:
        code = inspect.getsource(getattr(fs, name))
        line = "commission = notional * config.costs.commission_bps / 10_000.0"
        assert code.count(line) == 1
        code = code.replace(
            line,
            "commission = max(notional * config.costs.commission_bps / 10_000.0, _fee_floor - notional * config.costs.transfer_fee_bps / 10_000.0)",
        )
        exec(code, fs.__dict__)
    native = fs._affordable_lot_quantity

    def afford(cap, price, config):
        return min(
            native(cap, price, config),
            max(
                0,
                int((cap - E["minimum_commission"]) / price)
                // config.lot_size
                * config.lot_size,
            ),
        )

    fs._affordable_lot_quantity = afford
    fs._build_report = lambda *a, **kw: {}
    print("READY", time.ctime(), flush=True)


def tie(seed):
    return np.random.default_rng(seed).random(len(P))


def picks(score, random):
    order = np.lexsort((random, -score, daycodes))
    ix = order[starts[:, None] + np.arange(3)]
    return np.take_along_axis(ix, np.lexsort((ids[ix], -score[ix]), axis=1), axis=1)


def pred(ix, score):
    k = ix.ravel()
    return P.loc[k, ["signal_date", "instrument_id"]].assign(score=score[k])


def schedule(scores, calendar, market_up_ratio):
    a = scores.instrument_id.to_numpy().reshape(-1, 3)
    b = scores.score.to_numpy().reshape(-1, 3)
    sched = {}
    for i in range(len(days) - 2):
        sched[days[i + 1]] = dict(
            signal_date=days[i],
            planned_exit_date=days[i + 2],
            sleeve_id=(i + 1) % 2,
            market_up_ratio=market_up_ratio.get(days[i], np.nan),
            market_gate_pass=True,
            allocation_tier="full",
            name_budget_nav_fraction=None,
            score_gate_rejections=0,
            picks=[
                dict(
                    instrument_id=a[i, j],
                    score=float(b[i, j]),
                    selection_rank=j + 1,
                    allocation_multiplier=1.0,
                )
                for j in range(3)
            ],
        )
    return sched, [
        dict(
            event="signal_rejected",
            reason="insufficient_horizon",
            signal_date=days[-2],
            execution_date=pd.NaT,
            sleeve_id=pd.NA,
            cohort_id=pd.NA,
            instrument_id=pd.NA,
        )
    ]


def fast():
    code = inspect.getsource(fs.run_fixed_dual_sleeve_top3_backtest)
    fs._schedule = schedule
    code = (
        code[: code.index("    entry_schedule:")]
        + "    entry_schedule, insufficient_horizon = _schedule(scores,calendar,market_up_ratio)\n"
        + code[code.index("    sleeves = [") :]
    )
    exec(code, fs.__dict__)


def run(frame, bp=0):
    return ex.run_local_fixed_sleeve_backtest(
        frame,
        market,
        config=cfg,
        start_date="2018-01-01",
        end_date=str(END.date()),
        validation_hooks={"buy_extra_slippage_bps": bp},
    )


def audit(res, bp=0):
    t = res["trades"]
    n = res["nav"]
    assert len(n) == len(days) and n.trade_date.iloc[-1] == days[-1]
    cost = res["costs"]
    assert np.allclose(
        cost.loc[cost.side.eq("buy"), "entry_slippage_bps"], E["slippage_bps"] + bp
    )
    assert ((cost.commission + cost.transfer_fee) >= E["minimum_commission"] - 1e-8).all()
    assert np.allclose(t.target_name_budget / t.entry_portfolio_nav, 0.4 / 3)
    for side, pre, quan in [
        ("buy", "entry", "initial_quantity"),
        ("sell", "exit", "exit_quantity"),
    ]:
        v = t[quan] * t[pre + "_price"]
        fee = t[side + "_commission"] + t[side + "_transfer_fee"]
        expected = np.maximum(
            E["minimum_commission"],
            v * (cfg.costs.commission_bps + cfg.costs.transfer_fee_bps) / 10000,
        )
        assert np.allclose(fee, expected, rtol=0, atol=1e-7)
        if side == "sell":
            assert np.allclose(t.stamp_tax, v * cfg.costs.sell_tax_bps / 10000)
        else:
            assert np.allclose(t.buy_cost, v + expected)
    assert np.isfinite(n.total_asset).all() and n.total_asset.min() > 0
    return n.total_asset.to_numpy()


def persist(folder, res, bp=0):
    folder.mkdir(exist_ok=True)
    audit(res, bp)
    for k in ["nav", "trades", "costs", "rejections"]:
        res[k].to_parquet(folder / (k + ".parquet"), index=False)
    t = res["trades"]
    parts = []
    for side, pre, qty in [
        ("buy", "entry", "initial_quantity"),
        ("sell", "exit", "exit_quantity"),
    ]:
        u = pd.DataFrame(
            dict(
                side=side,
                instrument_id=t.instrument_id,
                trade_date=t.entry_date if side == "buy" else t.actual_exit_date,
                quantity=t[qty],
                price=t[pre + "_price"],
                reference=t[pre + "_reference_price"],
                commission=t[side + "_commission"],
                transfer=t[side + "_transfer_fee"],
                tax=0 if side == "buy" else t.stamp_tax,
            )
        )
        parts.append(u)
    pd.concat(parts, ignore_index=True).to_parquet(folder / "fills.parquet", index=False)
    dump(
        folder / "resolved_config.json",
        dict(
            policy=policy.POLICY_ID,
            execution=E,
            account=asdict(cfg),
            extra_buy_bp=bp,
            until=str(END.date()),
        ),
    )
    policy.validate(json.loads((folder / "resolved_config.json").read_text())["execution"])
