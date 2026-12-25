"""Frozen U1 forward additions. All consumers read only the physical development slices."""

from pathlib import Path
import os, json, hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TOP = Path(os.environ["TOP"]).resolve()
OUT = ROOT / "result/round49"
V = OUT / "private"
U = TOP / "research/U1_top3_20261222"
SOURCE = TOP / "research/pair_routes_2025"
PORT = SOURCE / "cn_stock_fixed_v1-6da659d575df"
DEP = SOURCE / "server_deploy"
KEYS = ["trade_date", "instrument_id"]
END = pd.Timestamp("2023-12-29")
FIRST = pd.Timestamp("2018-01-02")
YEARS = list(range(2018, 2024))
SEEDS = [17, 42, 73, 101, 202] + list(range(500, 645))
TIES = list(range(735100, 735130))
BASES = {"A": ["F02", "F15", "F18"], "B": ["F02", "F15", "F20"]}
PARAM = {"A": "P1", "B": "P2"}
BOTH = ["F02", "F15", "F18", "F20"]
FLOW = ["h4_large_net_to_turnover", "h4_retail_net_to_turnover", "h1_consistent_buy_ratio"]
CHIP = ["chip_overhang_60d", "pre_limit_vcp_ratio", "g3_days_since_limit", "b940d799"]
IND = ["ind_seal_rate_excess", "ind_has_high_board"]
GAP = ["d1_open_gap", "ind_d1_gap_excess"]
DIMS = dict(flow=FLOW, chip=CHIP, industry=IND, opening=GAP)
CANDIDATES = sum(DIMS.values(), [])
FAMILY = {x: k for k, cols in DIMS.items() for x in cols}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def seal(p, obj):
    text = (
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            sort_keys=True,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x),
        )
        + "\n"
    )
    if p.exists():
        check(p.read_text() == text, "frozen file changed: " + p.name)
    else:
        p.parent.mkdir(exist_ok=True, parents=True)
        with p.open("x") as f:
            f.write(text)


def parquet(path, columns=None, start=None, end=END):
    check(end <= END, "cutoff")
    terms = [("trade_date", "<=", end)]
    if start is not None:
        terms += [("trade_date", ">=", start)]
    x = pd.read_parquet(path, columns=columns, filters=terms)
    check(
        len(x) and x.trade_date.le(end).all() and not x.duplicated(KEYS).any(),
        "date/key boundary",
    )
    return x.sort_values(KEYS, ignore_index=True)


def load_spec():
    spec = read(PORT / "exhaust123_node_only_v1/spec.json")
    check(
        spec["seeds"] == SEEDS and spec["ties"] == TIES and spec["policy"] == PORT.name,
        "run identity",
    )
    check(
        [sha(DEP / x) for x in ("exhaust123.py", "account.py", "routes.py")] == spec["code"],
        "original runner changed",
    )
    check(
        sha(DEP / "zyquant_stock_costs.py")
        == "48e52c134dec0a8a4e4b432736d35a46aa2bc3abd87225f3077958817e079113",
        "cost policy",
    )
    return spec


def decision(child, parent):
    return dict(
        annual=child["annual"] > parent["annual"],
        sharpe=child["sharpe"] > parent["sharpe"],
        ex3=child["ex3"] > parent["ex3"],
        drawdown=child["dd"] >= parent["dd"] - 0.01,
        accounts=child["pass90"] >= 85,
    )


def eligible(corr):
    return np.isfinite(corr) and abs(corr) < 0.45


def group_metric(nav, dates):
    dates = pd.DatetimeIndex(dates)
    check(
        nav.ndim == 2
        and nav.shape[1] == len(dates)
        and np.isfinite(nav).all()
        and (nav > 0).all(),
        "invalid assets",
    )
    ends = np.r_[np.where(np.diff(dates.year))[0], len(dates) - 1]
    g = np.diff(np.log(np.column_stack([nav[:, 0], nav[:, ends]])), axis=1)
    r = np.diff(nav, axis=1) / nav[:, :-1]
    result = pd.DataFrame(
        dict(
            annual=(nav[:, -1] / nav[:, 0]) ** (365.25 / (dates[-1] - dates[0]).days) - 1,
            sharpe=r.mean(1) / r.std(1, ddof=1) * np.sqrt(252),
            dd=(nav / np.maximum.accumulate(nav, axis=1) - 1).min(1),
        )
    )
    for n in (1, 2, 3):
        if g.shape[1] > n:
            result[f"ex{n}"] = np.expm1(np.sort(g, axis=1)[:, :-n].mean(1))
    if "ex3" in result:
        result["passed"] = (result.dd >= -0.35) & (result.ex3 > 0.10)
    for y, v in zip(dates.year[ends], g.T):
        result[str(y)] = np.expm1(v)
    return result
