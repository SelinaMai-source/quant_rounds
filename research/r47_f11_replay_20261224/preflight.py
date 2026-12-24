"""Authenticate archived scores and reproduce F11 from original point-in-time masks."""

from freeze import CODES, ENGINE, HEADS, HERE, OLD, ROOT, require, sha, verify
import json
from pathlib import Path
import pandas as pd
from core.round44 import native as n
from core.round45 import protocol as p, signals as ranking
from core.round48 import account as native
from core.round48.contract import H, FIELDS

CUT = pd.Timestamp("2026-07-24")
START = pd.Timestamp("2024-01-01")
SINGLE = "five_g1_ret_5_open"


def authenticate():
    protocol = verify()
    require(n.CANDIDATE_CODE == protocol["reference"] and n.CUT == CUT, "wrong baseline")
    require(Path(n.__file__).resolve().is_relative_to(ENGINE.resolve()), "wrong source root")
    require(
        Path(n.accounts.native.__file__).resolve().is_relative_to((ENGINE / "src").resolve()),
        "wrong native engine",
    )
    require(
        n.read(ROOT / "result/round7/conclusion.json")["candidate"] == n.CANDIDATE_CODE,
        "baseline mismatch",
    )
    require(
        n._check_sources() == n.read(OLD / "frozen_manifest.json")["version"], "data vintage"
    )
    scores = {}
    folds = []
    for h in HEADS:
        path = OLD / "private/scores" / (h + ".parquet")
        n.verify_hash(path, protocol["scores"][h])
        frame = pd.read_parquet(path, columns=n.PRED, filters=[("signal_date", "<", CUT)])
        require(
            frame.signal_date.min().year == 2018
            and frame.signal_date.max() < CUT
            and not frame.duplicated(n.SIG).any(),
            "score dates",
        )
        scores[h] = frame
        spec = n.read(path.with_suffix(".json"))
        if h != SINGLE:
            name = h.split("_")[0]
            require(
                spec["original"] and list(n.HEADS[name].features) == spec["features"],
                "original head",
            )
            previous = pd.read_parquet(
                n.SOURCE / f"private/scopes/{name}_base.parquet",
                columns=n.PRED,
                filters=[("signal_date", "<", CUT)],
            )
            n._same(n.order(frame), n.order(previous))
        else:
            require(
                spec["features"] == [f for f in FIELDS if f != "g1_ret_5"] + ["fb_open_count"]
                and spec["seeds"] == list(n.SEEDS),
                "feature or seed drift",
            )
            folds = spec["folds"]
    raw = p.OLD / "features_full.parquet"
    n.verify_hash(raw, p.RAW_SHA)
    x = pd.read_parquet(
        raw,
        columns=n.SIG + ["fb_open_count"],
        filters=[("signal_date", ">=", pd.Timestamp("2021-01-01")), ("signal_date", "<", CUT)],
    )
    x = (
        x.rename(columns={"signal_date": "trade_date"})
        .set_index(n.KEYS)
        .sort_index()
        .fb_open_count.astype(float)
    )
    require(x.index.is_unique, "raw duplicates")
    fields = n.KEYS + FIELDS
    forecast = pd.read_parquet(
        n.SOURCE / "data/five_candidates.parquet",
        columns=fields,
        filters=[("trade_date", ">=", START), ("trade_date", "<", CUT)],
    ).dropna(subset=FIELDS)
    audit = []
    for year in (2024, 2025, 2026):
        year_start = pd.Timestamp(year, 1, 1)
        tr = pd.read_parquet(
            n.SOURCE / "data/five_train.parquet",
            columns=fields + [H.target, H.label_end_column],
            filters=[
                ("trade_date", ">=", pd.Timestamp(year - 3, 1, 1)),
                ("trade_date", "<", year_start),
                (H.label_end_column, "<", year_start),
            ],
        )
        ys = list(native.folds(tr, forecast, [year]))
        _, fit, test, _, _ = ys[0]
        row = dict(
            year=year,
            train=len(fit),
            test=len(test),
            maturity=str(fit[H.label_end_column].max().date()),
        )
        require(all(row[k] == folds[year - 2018][k] for k in row), "training folds")
        for name in HEADS[:2]:
            base = name != SINGLE
            same = native.fit(ys) if base else native.fit(ys, "g1_ret_5", x)
            old = scores[name]
            n._same(same, n.order(old[old.signal_date.dt.year == year]))
        audit.append(row)
    parts = {}
    inputs = n._risk_inputs()
    for i, code in enumerate(CODES):
        a = n._plan(scores[HEADS[i]], scores[HEADS[2]], inputs)
        path = OLD / "private/plans" / (code + ".parquet")
        n.verify_hash(path, protocol["plans"][code])
        archived = pd.read_parquet(path, filters=[("signal_date", "<", CUT)])
        n._same(a["signals"], archived)
        parts[code] = a
    top = [ranking.ranks(d["pre_risk_fused"]) for d in parts.values()]
    require(top[0].index.equals(top[1].index), "dates")
    mult = [
        d["daily_risk"].set_index("signal_date").allocation_multiplier for d in parts.values()
    ]
    changes = top[0].ne(top[1]).any(axis=1)
    risk = mult[0].ne(mult[1])

    def count(s):
        return {str(y): int(s[s.index.year == y].sum()) for y in range(2024, 2027)}

    proof = dict(
        folds=audit,
        match_original_five=True,
        match_original_ten=True,
        match_rebuilt_five=True,
        match_archived_plans=True,
        changed_top2=count(changes),
        changed_risk=count(risk),
        protocol_sha256=sha(HERE / "locked.json"),
        verified_engine=n._source_hash(n.accounts.native.__file__),
        ten=n.frame_digest(scores[HEADS[2]]),
    )
    return {code: d["signals"] for code, d in parts.items()}, proof


if __name__ == "__main__":
    _, proof = authenticate()
    print(json.dumps(proof, indent=2))
    (HERE / "verification.json").write_text(json.dumps(proof, indent=2))
