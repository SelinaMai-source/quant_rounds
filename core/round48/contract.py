"""The research clock, native identity and eligibility rules."""

from __future__ import annotations
from pathlib import Path
from hashlib import sha256
import json
import pandas as pd
import numpy as np
from core.round44 import native as n

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "result/round48"
P = OUT / "private"
DATA = P / "development"
START = pd.Timestamp("2018-01-02")
END = pd.Timestamp("2023-12-29")
H = n.HEADS["five"]
FIELDS = list(H.features)
KEYS = n.KEYS
REF = "R7_REF"
CODES = ["R48_C1_OWN_TOP1", "R48_C2_OWN_TOP1_L15", "R48_C3_EXT_TOP1", "R48_C4_RESEAL_COMP"]
SEEDS = list(range(48001, 48051))
YEARS = tuple(range(2018, 2024))
FLAGS = {"PRODUCTION_CONFIG_CHANGED": False, "AUTO_PROMOTE": False}


def check(value, reason):
    if not value:
        raise ValueError(reason)


check(
    n.CANDIDATE_CODE == "R7_FS01122_DUAL90_10_CLEAN"
    and len(FIELDS) == 14
    and len(n.HEADS["ten"].features) == 13,
    "parent identity",
)


def freeze(file, data):
    text = (
        json.dumps(
            data,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
            default=lambda v: v.item() if isinstance(v, np.generic) else str(v),
        )
        + "\n"
    )
    if file.exists():
        check(file.read_text() == text, f"{file.name} changed")
    else:
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("x") as stream:
            stream.write(text)


def load(file):
    return json.loads(file.read_text())


def sha(file):
    h = sha256()
    with file.open("rb") as f:
        for part in iter(lambda: f.read(2**20), b""):
            h.update(part)
    return h.hexdigest()


def dev(name):
    record = load(OUT / "data_audit.json")["tables"][name]
    file = DATA / (name + ".parquet")
    check(sha(file) == record["sha256"], name)
    return pd.read_parquet(file)


def permitted(row, ref):
    return {
        "sharpe": row["sharpe"] >= max(1.2868, ref["sharpe"]) + 0.03,
        "years": row["wins_year"] >= 4,
        "drawdown": row["max_dd"] <= ref["max_dd"] + 1e-12,
        "permutation": row["rank"] <= 5,
    }


def preregister():
    from .features import SIGNS

    freeze(
        OUT / "protocol.json",
        dict(
            **FLAGS,
            baseline=n.CANDIDATE_CODE,
            start=str(START.date()),
            end=str(END.date()),
            ten="frozen archived predictions",
            five=FIELDS,
            weights={"ten": 0.9, "five": 0.1},
            new_signs=SIGNS,
            external="pre-oriented, fixed before handoff",
            population="native candidate mask with opening floor; pre-risk ranks 2 and 3 only for boundary",
            factor_screen="max absolute mean daily Spearman vs original 14 < .60, positive pooled daily residual RankIC and at least four positive years, boundary agreement > .51. Score ties half. No target ties.",
            order="Descending positive years, mean signed partial RankIC, pair accuracy, then ascending id. No account selection.",
            candidates=dict(
                zip(
                    CODES,
                    [
                        "best own for g1_ret_5",
                        "best own for h1_last15m_volume_ratio",
                        "best external for g1_ret_5",
                        "all passing oriented equal-weight daily percentile ranks for g1_ret_5. At least two, all required.",
                    ],
                )
            ),
            permutations=SEEDS,
            permutation="Within date exchange finite values, same mapping across folds, refit Five; rank=1 + count(null >= observed).",
            gate=dict(
                min_dev_sharpe_delta=0.03,
                min_reference=1.2868,
                min_year_wins=4,
                max_dd_deterioration_pp=0,
                max_permutation_rank=5,
                max_admitted=3,
                tie_break="descending development Sharpe, then code",
            ),
            later_window=["2024-01-01", "2026-07-24"],
            later_policy="one use only after committed admission; no redesign",
            fee="ROUND7_FLAT_5BP",
        ),
    )
