"""Pairwise counterfactual orderings, immutable reference scores, original daily sizing."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd

from core.round44 import native as n
from core.round44 import screen
from core.round44.native import CUT, REF, SIG, baseline, require
from core.round44.run import transform

from . import hf
from . import protocol as p

DAY = "signal_date"


def permute(series, seed):
    rng = np.random.default_rng(seed)
    values = series.to_numpy(copy=True)
    for idx in series.groupby(level=0, sort=True).indices.values():
        ok = idx[np.isfinite(values[idx])]
        values[ok] = rng.permutation(values[ok])
    return pd.Series(values, index=series.index, name=series.name)


def single_residual(job):
    # A single RHS avoids column-position-dependent roundoff in batched LAPACK
    # solves. Each replicate and the suffix perturbation follow the same path.
    h, x = job
    return screen.fold(n.HEADS[h], x.to_frame(), CUT)[0]


def residual_matrix(raw, workers):
    x = raw[p.LOCAL[0]]
    panel = {p.RES: x}
    for code, seed in zip(p.nulls(p.RES), p.RS, strict=True):
        panel[code] = permute(x, seed)
    pd.testing.assert_series_equal(
        panel[p.nulls(p.RES)[0]], transform(x.to_frame(), "SHUFFLE").iloc[:, 0]
    )
    for mode in p.PROBES:
        panel[p.RES + "_" + mode] = transform(x.to_frame(), mode).iloc[:, 0]
    z = pd.DataFrame(panel)
    require(
        len({n._signature(z[k])["complete"] for k in z}) == len(z.columns),
        "Repeated permutations",
    )
    with ProcessPoolExecutor(min(workers, 18), mp_context=get_context("fork")) as pool:
        delta = {
            h: pd.concat(pool.map(single_residual, [(h, z[k]) for k in z]), axis=1)
            for h in n.HEADS
        }
    for data in delta.values():
        prefix = data.loc[: n.PREFIX]
        np.testing.assert_array_equal(prefix[p.RES], prefix[p.RES + "_FUTURE"])
    return delta


def tied(base, alternative):
    """Lexicographic order. An equal pair stays tied. Strict base inequalities cannot cross."""
    z = base.merge(alternative, on=SIG, suffixes=("", "_alt"), validate="one_to_one")
    require(len(z) == len(base) == len(alternative), "Tie universe changed")
    low = z.groupby(DAY).score.rank(method="min")
    second = z.groupby([DAY, "score"]).score_alt.rank(method="average")
    return z[SIG].assign(score=low + second - 1)


def ordinal(base, alternative):
    z = base.merge(alternative, on=SIG, suffixes=("", "_alt"), validate="one_to_one")
    require(len(z) == len(base) == len(alternative), "Missing fused candidates")
    z = z.sort_values(
        [DAY, "score", "score_alt", "instrument_id"], ascending=[True, False, False, True]
    )
    return (
        z[SIG]
        .assign(score=1.0 + z.groupby(DAY).cumcount(ascending=False))
        .reset_index(drop=True)
    )


def eligible(alpha, frame):
    work = frame.set_index(SIG).score.reindex(pd.MultiIndex.from_frame(alpha[SIG])).sort_index()
    return work


def blend(alpha, base, scores, code):
    if scores.isna().all():
        return alpha.copy()
    require(np.isfinite(scores).all(), "Partial HF score coverage")

    def rank(x):
        return x.groupby(level=0).rank(method="average", pct=True)

    ten, five = (rank(eligible(alpha, base[h])) for h in ("ten", "five"))
    require(
        scores.index.equals(ten.index) and ten.notna().all() and five.notna().all(),
        "HF universe changed",
    )
    t = {"R45_HF_W05": 0.85, "R45_HF_W10": 0.80}[code]
    return baseline.order(
        (t * ten + 0.10 * five + p.WEIGHTS[code] * rank(scores)).rename("score").reset_index()
    )


def hf_jobs(raw, workers):
    scores = {}
    audits = {}
    for mode in ("S0", *p.PROBES):
        y, checks = hf.train(transform(raw, mode), workers)
        if mode == "S0":
            require(np.isfinite(y.score).all(), "Unscored head")
        elif mode == "FUTURE":
            require(
                n._prefix(y, n.PREFIX) == n._prefix(scores["S0"], n.PREFIX)
                and n._prefix(y, CUT) != n._prefix(scores["S0"], CUT),
                "Invalid HF perturbation",
            )
        else:
            require(y.score.isna().all(), "Nonempty ALLNAN head")
        scores[mode], audits[mode] = y, checks
    n.write_json(p.OUT / "hf_folds.json", audits)
    return scores


def ranks(alpha):
    z = baseline.order(alpha).groupby(DAY, sort=False).head(2).copy()
    z["position"] = z.groupby(DAY).cumcount() + 1
    return z.pivot(index=DAY, columns="position", values="instrument_id").fillna("")


def diagnostics(code, alpha, state, tied_alpha=None, fused=None):
    before, after = ranks(REFERENCE["pre_risk_fused"]), ranks(alpha)
    require(before.index.equals(after.index), "Changed daily calendar")
    a, b = [
        x.set_index(DAY).allocation_multiplier.sort_index()
        for x in (REFERENCE["daily_risk"], state)
    ]
    z = pd.DataFrame(
        {
            "rank1": before[1] != after[1],
            "rank2": before[2] != after[2],
            "changed_order": (before != after).any(axis=1),
            "risk_changed": a != b,
            "risk_up": b > a,
            "risk_down": b < a,
        }
    )
    if tied_alpha is not None:
        z["head_tie_changed"] = (before != ranks(tied_alpha)).any(axis=1)
        z["fused_tie_changed"] = (before != ranks(fused)).any(axis=1)
    z["days"] = 1
    return [
        dict(code=code, year=int(year), **row.to_dict())
        for year, row in z.groupby(z.index.year).sum().iterrows()
    ]


def prepare(task):
    code, owner, mode = task
    alpha0, state0 = REFERENCE["pre_risk_fused"], REFERENCE["daily_risk"]
    gaps, context, shared = INPUTS
    tie = fused = None
    plans = {}
    pieces = {}
    if owner == p.RES:
        heads = {h: n._overlay(base, PANELS[h][1], DELTA[h][code]) for h, base in BASE.items()}
        pieces.update(heads)
        alpha = baseline.fuse(heads["five"], heads["ten"], gaps)
        if mode not in p.PROBES:
            tie = baseline.fuse(
                tied(BASE["five"], heads["five"]), tied(BASE["ten"], heads["ten"]), gaps
            )
            fused = ordinal(alpha0, alpha)
            plans[code + "_TIE"] = baseline.apply_state(tie, state0)
            plans[code + "_FUSED"] = baseline.apply_state(fused, state0)
    else:
        scores = eligible(alpha0, HF[mode if mode in p.PROBES else "S0"])
        if isinstance(mode, int):
            scores = permute(scores, mode)
        alpha = blend(alpha0, BASE, scores, owner)
    signals, state, rules = baseline.scale(alpha, context, shared, frozen=True)
    require(
        (rules["style_low_threshold"], rules["auction_high_threshold"])
        == (0.32333333333333336, 0.5993333333333334),
        "Sizing thresholds changed",
    )
    plans[code] = signals
    pieces.update(pre_risk_fused=alpha, daily_risk=state, signals=signals)
    if mode not in p.PROBES:
        plans[code + "_FIX"] = baseline.apply_state(alpha, state0)
    if mode == "ALLNAN":
        for k, v in REFERENCE.items():
            n._same(pieces[k], v)
    if code in (p.RES, p.nulls(p.RES)[0]):
        original = (
            p.OLD
            / "accounts"
            / ("S0" if code == p.RES else "SHUFFLE")
            / "signals/fb_open_count__RESID_LINEAR"
        )
        for key in REFERENCE:
            n._same(pieces[key], pd.read_parquet(original / f"{key}.parquet"))
    return plans, diagnostics(code, alpha, state, tie, fused), n._signal_manifest(pieces)


def build(raw, workers, group):
    global BASE, PANELS, INPUTS, REFERENCE, HF, DELTA
    is_res = group == "residual"
    PANELS = {h: n._head_panel(head) for h, head in n.HEADS.items()}
    BASE = {h: frame[2] for h, frame in PANELS.items()}
    INPUTS = n._risk_inputs()
    REFERENCE = n._plan(BASE["five"], BASE["ten"], INPUTS)
    for k, v in REFERENCE.items():
        n._same(
            v,
            pd.read_parquet(
                n.SOURCE / f"private/strategies/{n.PRIOR}/{k}.parquet",
                filters=[(DAY, "<", CUT)],
            ),
        )
    alpha = REFERENCE["pre_risk_fused"]
    plans, diags, signatures = {}, [], {}
    if is_res:
        plans[REF] = REFERENCE["signals"]
        plans["ORDINAL_REF"] = baseline.apply_state(
            ordinal(alpha, alpha), REFERENCE["daily_risk"]
        )
        DELTA = residual_matrix(raw, workers)
    else:
        HF = hf_jobs(raw, workers)
    jobs = []
    for owner in [p.RES] if is_res else p.WEIGHTS:
        jobs += [(owner, owner, "S0")]
        jobs += [(k, owner, s) for k, s in zip(p.nulls(owner), p.SEEDS[owner], strict=True)]
        jobs += [(owner + "_" + mode, owner, mode) for mode in p.PROBES]
    print("Prepared features", group, len(jobs), flush=True)
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        for (code, owner, mode), (z, a, sig) in zip(jobs, pool.map(prepare, jobs), strict=True):
            if mode == "FUTURE":
                require(
                    all(v["prefix"] == signatures[owner][k]["prefix"] for k, v in sig.items()),
                    "Contaminated scoring prefix",
                )
                require(
                    sig["signals"]["complete"] != signatures[owner]["signals"]["complete"],
                    "Perturbation had no effect",
                )
            plans.update(z)
            diags.extend(a)
            signatures[code] = sig
    for h, v in BASE.items():
        n._same(v, n._head_panel(n.HEADS[h])[2])
    n.write_json(p.WORK / f"{group}_signals.json", signatures)
    pd.DataFrame(diags).to_csv(p.OUT / f"{group}_changes.csv", index=False)
    return plans
