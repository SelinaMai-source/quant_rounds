"""Development-only perturbation and invariance checks. Never used for model selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import models
from .common import HEADS, OUT, PRIV, dump, status
from .features import build_features, matrices


def scramble(frame, columns):
    """Permute whole feature vectors among the same session's identifiers."""
    shuffled = frame.copy()
    z = frame.reset_index()
    rng = np.random.default_rng(25017)
    order = z.assign(u=rng.random(len(frame))).sort_values(["trade_date", "u"]).index
    mask = frame.index.get_level_values(0)
    assert mask.equals(pd.DatetimeIndex(z.trade_date.iloc[order]))
    shuffled.loc[:, columns] = frame[columns].to_numpy()[order]
    return shuffled


def prefix_test():
    p, e, x = matrices()
    h = pd.read_parquet(PRIV / "height.parquet")
    cut = pd.Timestamp(2021, 12, 31)
    mask = p.index.get_level_values(0) <= cut
    h = h.loc[:cut]
    e = e.loc[mask].copy()
    p = p.loc[mask].copy()
    p.loc[p.next2_date.gt(cut), "label_e2_net"] = 1e6
    e.loc[e.entry.gt(cut), "close_limit"] = True
    pd.testing.assert_frame_equal(x.loc[mask], build_features(p, e, h), check_exact=True)
    return len(p)


def scramble_base(frame, columns):
    # Preserve each head's original complete-case mask, so a permutation
    # cannot move a test name across the eligibility boundary.
    kept = frame[columns].notna().all(axis=1)
    out = frame.copy()
    out.loc[kept, columns] = scramble(frame.loc[kept], columns)[columns]
    return out


def original_guard(year, panels, external):
    z, history, candidates, added = panels
    for h in HEADS:
        missing = candidates.copy()
        missing[h.name] = missing[h.name].assign(**{key: np.nan for key in h.features})
        with patch.object(models, "panels", return_value=(z, history, missing, added)):
            for inner in (True, False):
                try:
                    models.fold(year, inner, external)
                except models.EmptyHead as exc:
                    if exc.args != (h.name,):
                        raise
                else:
                    raise ValueError("An all-missing required head emitted predictions")


def null_paths(year, mode, data, expected):
    # Both real inner selection and outer candidate prediction are rerun.
    # Training never observes a non-null added value, even if one appears at test time.
    with patch.object(models, "panels", return_value=data):
        empty, choice, evidence = models.run_year((year, mode), probe=np.nan)
        attack, second, checks = models.run_year((year, mode), probe=12345.0)
    if (
        choice != second
        or len(evidence) != 4
        or evidence != checks
        or any(r["usable_additions"] or not r["dropped_additions"] for r in evidence)
    ):
        raise ValueError("Training-empty features changed the inner path")
    pd.testing.assert_frame_equal(empty, attack, check_exact=True)
    ref = pd.read_parquet(
        PRIV / "internal.parquet",
        filters=[
            ("trade_date", ">=", pd.Timestamp(year, 1, 1)),
            ("trade_date", "<", pd.Timestamp(year + 1, 1, 1)),
        ],
    )
    choices = pd.read_csv(OUT / "inner_selection.csv")
    base = choices[(choices.year == year) & (choices["mode"] == "internal")].iloc[0]
    if any(choice[k] != base[k] for k in ("days_sha256", "penalty", "chosen", "common_days")):
        raise ValueError("Null additions changed model choice")
    names = {}
    for col in expected:
        key = (
            "V5"
            if col in ("refit", "C_EXT_ONLY") or col.startswith("A_")
            else ("B_INNER" if col == "C_FULL" else col)
        )
        pd.testing.assert_series_equal(
            empty[col], ref[key], check_exact=True, check_names=False
        )
        names[col] = key
    return names


def check(task):
    mode, year = task
    universe, history, candidates, added = models.panels()
    mask = lambda x: x.loc[x.index.get_level_values(0).year <= year].copy()
    hist = {k: mask(v) for k, v in history.items()}
    test = {k: mask(v) for k, v in candidates.items()}
    z = mask(universe)
    # Remove observation outcomes in the prediction year and overwrite
    # labels maturing after the training cutoff, independently of key order.
    z.loc[z.index.get_level_values(0).year >= year, "label_exit_rule_net"] = np.nan
    for h in HEADS:
        for t in (hist[h.name], test[h.name]):
            t.loc[t[h.label_end_column].dt.year.ge(year), h.target] = 1.0e6
    ext = mask(pd.read_parquet(PRIV / "composite.parquet")) if mode == "external" else None
    expected = pd.read_parquet(
        PRIV / (mode + ".parquet"),
        filters=[
            ("trade_date", ">=", pd.Timestamp(year, 1, 1)),
            ("trade_date", "<", pd.Timestamp(year + 1, 1, 1)),
        ],
    )
    if mode == "internal":
        expected = expected.rename(columns={"V5": "refit"})
    shuffle = lambda x: x.sample(frac=1.0, random_state=17)
    data = (
        z,
        {k: shuffle(v) for k, v in hist.items()},
        {k: shuffle(v) for k, v in test.items()},
        shuffle(mask(added)),
    )
    with patch.object(models, "panels", return_value=data):
        identical, _, _ = models.run_year((year, mode))
    pd.testing.assert_frame_equal(
        expected, identical[expected.columns], check_exact=True, check_dtype=False
    )
    base_columns = {h.name: list(h.features) for h in HEADS}
    changed = (
        z,
        {k: scramble_base(v, base_columns[k]) for k, v in hist.items()},
        {k: scramble_base(v, base_columns[k]) for k, v in test.items()},
        scramble(mask(added), list(added)),
    )
    with patch.object(models, "panels", return_value=changed):
        if ext is not None:
            alt = scramble(ext, list(ext))
            outer, _ = models.fold(year, False, alt)
            inner, _ = models.fold(year, True, alt)
            pick = models.decision(inner, z, year)
            outer["M3"] = outer.base - pick["penalty"] * outer.crash
            perturbed = outer[["C_EXT_ONLY"]].assign(C_FULL=outer[pick["chosen"]])
        else:
            perturbed, _, _ = models.run_year((year, mode))
    original_guard(year, data, ext)
    matched = null_paths(year, mode, data, expected)
    if not perturbed.index.equals(expected.index):
        raise ValueError("Permutation changed eligibility")
    rows = []
    for col in expected:
        mismatch = float((perturbed[col] - expected[col]).abs().gt(1e-12).mean())
        if not mismatch > 0:
            raise ValueError("Unexpected invariance under cross-sectional shuffle")
        rows.append(
            {
                "year": year,
                "code": "V5" if col == "refit" else col,
                "keys": len(expected),
                "ALLNAN": "PASS",
                "allnan_reference": matched[col],
                "shared_required_guard": "PASS",
                "test_only_injection": "PASS",
                "inner_null_invariance": "PASS",
                "SHUFFLE": "PASS",
                "within_session_permutation": "PASS",
                "target_perturbation": "PASS",
                "permuted_score_change_share": mismatch,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["internal", "external"], default="internal")
    args = parser.parse_args()
    prefix = prefix_test()
    with ProcessPoolExecutor(max_workers=6, mp_context=get_context("fork")) as pool:
        rows = [
            row
            for group in pool.map(check, [(args.mode, y) for y in range(2018, 2024)])
            for row in group
        ]
    table = pd.DataFrame(rows)
    path = OUT / "control_detail.csv"
    if args.mode == "external":
        prev = pd.read_csv(path)
        table = pd.concat([prev[~prev.code.str.startswith("C_")], table], ignore_index=True)
    table.to_csv(path, index=False)
    dump(
        OUT / "controls.json",
        {
            "passed": True,
            "n_design_years": len(table),
            "prefix_keys": prefix,
            "shared_required_guard": "Missing either original head blocks inner and outer prediction through the real eligibility guard.",
            "ALLNAN": "Actual inner and outer fits with training-empty additions. Compare to the matching reference for each design. Injecting test-only values must have no effect.",
            "SHUFFLE": "Key-preserving reorder with held-out and immature label corruption leaves scores exactly unchanged.",
            "permutation": "Within-session feature permutation changes predictions. No performance threshold or selection.",
        },
    )
    status("control")
    status("CHECK_ALLNAN_PATHS")
    print("PASS controls", len(table))
