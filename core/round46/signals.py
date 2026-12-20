"""Frozen original scores with two daily rank blends and two predeclared residuals."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd

from core.round44 import native as n
from core.round44 import screen
from core.round44.native import CUT, REF, baseline, require
from core.round44.run import transform
from core.round45.signals import eligible, permute, ranks

from . import hf, ridge
from . import protocol as p


def shuffle_vectors(raw, seed):
    """Permute joint observations, preserving dependence and the missing-value mask."""
    generator = np.random.default_rng(seed)
    a = raw.to_numpy(copy=True)
    mask = np.isfinite(a).astype(int) @ (1 << np.arange(a.shape[1]))
    groups = raw.groupby([raw.index.get_level_values(0), mask], sort=True).indices
    for positions in groups.values():
        if len(positions) > 1:
            a[positions] = a[generator.permutation(positions)]
    return pd.DataFrame(a, index=raw.index, columns=raw.columns)


def blend(alpha, base, scores, code):
    if scores.isna().all():
        return alpha.copy()

    def ranked(x):
        return x.groupby(level=0).rank(method="average", pct=True)

    ten, five = (ranked(eligible(alpha, base[h])) for h in ("ten", "five"))
    require(
        scores.index.equals(ten.index)
        and np.isfinite(scores).all()
        and ten.notna().all()
        and five.notna().all(),
        "Incomplete HF input",
    )
    t, f, w = p.HF[code]
    return baseline.order(
        (t * ten + f * five + w * ranked(scores)).rename("score").reset_index()
    )


def correction(head, raw, owner):
    if owner == p.PAIR:
        left = screen.fold(head, raw[[p.OPEN]], CUT)[0][p.OPEN]
        right = screen.fold(head, raw[[p.HHI]], CUT)[0][p.HHI]
        require(left.index.equals(right.index), "Residual heads differ in eligibility")
        return 0.5 * left + 0.5 * right
    require(owner == p.RIDGE, "Unregistered residual")
    return ridge.fold(head, raw, CUT)


def overlay(head, raw, owner, panels):
    _, forecast, base = panels[head.name]
    delta = correction(head, raw, owner)
    require(delta.index.is_unique and np.isfinite(delta).all(), "Invalid correction")
    mask = pd.MultiIndex.from_frame(forecast.loc[forecast.d1_open_gap.ge(n.GAP_FLOOR), n.KEYS])
    require(
        len(mask) == len(delta) and mask.isin(delta.index).all(), "Incomplete residual coverage"
    )
    return n._overlay(base, forecast, delta)


def changes(before, after, name):
    a, b = (ranks(v["pre_risk_fused"]) for v in (before, after))
    old, new = (
        v["daily_risk"].set_index("signal_date").allocation_multiplier for v in (before, after)
    )
    require(a.index.equals(b.index) and old.index.equals(new.index), "Mismatched scoring dates")
    diff = a != b
    stats = pd.DataFrame(
        {
            "rank1": diff[1],
            "rank2": diff[2],
            "changed_days": diff.any(axis=1),
            "risk_changes": old != new,
            "risk_up": new > old,
            "risk_down": new < old,
        }
    )
    stats["sessions"] = 1
    return [
        {"code": name, "year": int(year), **row.to_dict()}
        for year, row in stats.groupby(stats.index.year).sum().iterrows()
    ]


def score(job):
    name, owner, mode = job
    gap, context, shared = INPUTS
    alpha0 = REFERENCE["pre_risk_fused"]
    parts = {}
    if owner in p.HF:
        scores = HF_SCORES[mode if mode in p.PROBES else "S0"]
        if isinstance(mode, int):
            scores = permute(scores, mode)
        alpha = blend(alpha0, BASE, scores, owner)
        parts["third_head"] = scores.rename("score").reset_index()
    else:
        raw = shuffle_vectors(RAW, mode) if isinstance(mode, int) else transform(RAW, mode)
        for h, head in n.HEADS.items():
            parts[h] = overlay(head, raw, owner, PANELS)
        alpha = baseline.fuse(parts["five"], parts["ten"], gap)
    signals, state, rules = baseline.scale(alpha, context, shared, frozen=True)
    require(
        (rules["style_low_threshold"], rules["auction_high_threshold"])
        == (0.32333333333333336, 0.5993333333333334),
        "Original thresholds changed",
    )
    parts.update(pre_risk_fused=alpha, daily_risk=state, signals=signals)
    plans = {name: signals}
    if mode not in p.PROBES:
        plans[name + "_FIX"] = baseline.apply_state(alpha, REFERENCE["daily_risk"])
    elif mode == "ALLNAN":
        for key, table in REFERENCE.items():
            n._same(parts[key], table)
        if owner not in p.HF:
            for h in BASE:
                n._same(parts[h], BASE[h])
    return plans, changes(REFERENCE, parts, name), n._signal_manifest(parts)


def train_hf(raw, workers, alpha):
    scores, details = {}, {}
    for mode in ["S0", *p.PROBES]:
        pred, details[mode] = hf.train(transform(raw, mode), workers)
        require(
            pred.score.isna().all() if mode == "ALLNAN" else np.isfinite(pred.score).all(),
            "HF score missing or false ALLNAN",
        )
        scores[mode] = eligible(alpha, pred)
    for x, y in zip(details["S0"], details["FUTURE"], strict=True):
        if x["year"] <= 2023:
            require(x == y, "Future perturbation modified HF training or scores")
    n.write_json(p.OUT / "hf_folds.json", details)
    return scores


def build(raw, group, workers):
    global BASE, PANELS, REFERENCE, INPUTS, HF_SCORES, RAW
    PANELS = {h: n._head_panel(head) for h, head in n.HEADS.items()}
    BASE = {h: frame[2] for h, frame in PANELS.items()}
    INPUTS = n._risk_inputs()
    REFERENCE = n._plan(BASE["five"], BASE["ten"], INPUTS)
    for key, value in REFERENCE.items():
        n._same(
            value,
            pd.read_parquet(
                n.SOURCE / f"private/strategies/{n.PRIOR}/{key}.parquet",
                filters=[("signal_date", "<", CUT)],
            ),
        )
    jobs = []
    plans, proof, diagnostics = {}, {}, []
    if group == "hf":
        plans[REF] = REFERENCE["signals"]
        HF_SCORES = train_hf(raw[[p.OPEN, p.EXT]], workers, REFERENCE["pre_risk_fused"])
    else:
        RAW = raw[[p.OPEN, p.HHI]] if group == "pair" else raw[p.FEATURES]
    for owner in p.GROUPS[group]:
        jobs.append((owner, owner, "S0"))
        jobs.extend((owner + "_" + mode, owner, mode) for mode in p.PROBES)
        jobs.extend((k, owner, s) for k, s in zip(p.nulls(owner), p.SEEDS, strict=True))
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        for i, ((name, owner, mode), (z, stats, sig)) in enumerate(
            zip(jobs, pool.map(score, jobs), strict=True), 1
        ):
            if mode == "FUTURE":
                require(
                    all(proof[owner][k]["prefix"] == v["prefix"] for k, v in sig.items()),
                    "Future perturbation changed the past",
                )
                require(
                    sig["signals"]["complete"] != proof[owner]["signals"]["complete"],
                    "Ineffective perturbation",
                )
            plans.update(z)
            proof[name] = sig
            diagnostics.extend(stats)
            if i % 10 == 0:
                print("Scored", group, i, "of", len(jobs), flush=True)
    for owner in p.GROUPS[group]:
        require(
            len({proof[k]["signals"]["complete"] for k in [owner, *p.nulls(owner)]}) == 51,
            "Identical shuffled predictions",
        )
    for h, base in BASE.items():
        n._same(base, n._head_panel(n.HEADS[h])[2])
    pd.DataFrame(diagnostics).to_csv(p.OUT / f"{group}_changes.csv", index=False)
    n.write_json(p.WORK / f"{group}_checks.json", proof)
    return plans
