"""Reconcile the precommitted schedule, every local receipt and the control books."""

from pathlib import Path

import pandas as pd

from core.round44 import native as n
from core.round44.native import REF, require

from . import protocol as p


def coverage():
    audits = n.read(p.OUT / "hf_folds.json")
    rows = []
    for fold, counter in zip(audits["S0"], audits["FUTURE"], strict=True):
        require(
            fold["seeds"] == list(n.SEEDS)
            and fold["actual_features"] == p.LOCAL + p.EXT
            and fold["max_label_maturity"] < str(fold["year"]) + "-01-01",
            "Invalid HF training",
        )
        if fold["year"] <= 2023:
            require(fold == counter, "HF prefix training mismatch")
        for name in fold["actual_features"]:
            rows.append(
                {
                    "year": fold["year"],
                    "factor": name,
                    "train_n": fold["training_rows"],
                    "predict_n": fold["prediction_rows"],
                    "train_coverage": fold["training_observed"][name] / fold["training_rows"],
                    "predict_coverage": fold["forecast_observed"][name]
                    / fold["prediction_rows"],
                }
            )
    pd.DataFrame(rows).to_csv(p.OUT / "coverage.csv", index=False)


def reconcile(ledger):
    require(
        len(ledger) == len(set(p.tasks()))
        and set(ledger[["stage", "fee", "code"]].itertuples(index=False, name=None))
        == set(p.tasks()),
        "Missing or extra native replay",
    )
    require(ledger.domain.nunique() == 1 and ledger.book.is_unique, "Book lineage changed")
    unique = ledger.drop_duplicates("code")
    for col in ("signal_sha256", "risk_sha256"):
        require(ledger.groupby("code")[col].nunique().eq(1).all(), "Cross-account input drift")
    reference = unique.set_index("code").at[REF, "risk_sha256"]
    fixed = unique.code.str.endswith(("_FIX", "_FUSED", "_TIE", "_ALLNAN")) | unique.code.eq(
        "ORDINAL_REF"
    )
    require(unique.loc[fixed, "risk_sha256"].eq(reference).all(), "Fixed sizing changed")
    for k in p.SEEDS:
        shas = unique.set_index("code").loc[[k, *p.nulls(k)], "signal_sha256"]
        require(shas.is_unique, "A shuffle left every score unchanged")
    return int(fixed.sum())


def run():
    require(p.sha(p.REG) == n.read(p.LOCK)["registry_sha256"], "Modified registry")
    registered = pd.concat(
        [pd.read_csv(p.OUT / (mode + "_receipts.csv")) for mode in ["residual", "hf"]]
    )
    fixed = reconcile(registered)
    root = p.WORK / "accounts"
    for row in registered.itertuples():
        folder = n._ledger_folder(root, (row.stage, row.fee, row.code))
        require(
            p.sha(folder / "summary.json") == row.summary_sha256
            and p.sha(root / "daily" / row.stage / row.fee / (row.code + ".parquet"))
            == row.daily_sha256,
            "Altered native account",
        )

    def day(stage, code):
        return pd.read_parquet(root / "daily" / stage / "S0" / f"{code}.parquet")

    receipts = {}
    for group in ["residual", "hf"]:
        proof = n.read(p.WORK / f"{group}_signals.json")
        for name in [p.RES] if group == "residual" else p.WEIGHTS:
            for k, v in proof[name].items():
                alt = proof[name + "_FUTURE"][k]
                require(v["prefix"] == alt["prefix"], "Prefix changed")
            require(
                proof[name]["signals"]["complete"]
                != proof[name + "_FUTURE"]["signals"]["complete"],
                "No future perturbation",
            )
            for stage in ("stage1", "stage2"):
                n._same(day(stage, REF), day(stage, name + "_ALLNAN"))
            a, b = day("stage1", name), day("stage1", name + "_FUTURE")
            n._same(a[a.trade_date <= n.PREFIX], b[b.trade_date <= n.PREFIX])
            receipts[name] = {
                "ALLNAN_both_stages_exact": True,
                "future_prefix_scores_risk_daily_exact": True,
                "prefix_days": int(a.trade_date.le(n.PREFIX).sum()),
                "distinct_shuffles": len(p.nulls(name)),
            }
    for stage in ("stage1", "stage2"):
        for mode, code in [("S0", p.RES), ("SHUFFLE", p.nulls(p.RES)[0])]:
            old = (
                p.OLD
                / "accounts"
                / mode
                / "daily"
                / stage
                / "S0/fb_open_count__RESID_LINEAR.parquet"
            )
            n._same(pd.read_parquet(old), day(stage, code))
    coverage()
    n.write_json(
        p.OUT / "verification.json",
        {
            "registered_verified_books": len(registered),
            "fixed_risk_and_identity_paths": fixed,
            "manifest_sha256": p.sha(p.LOCK),
            "execution_domain": registered.domain.iloc[0],
            "data_version": n._check_sources(),
            "R44_real_and_first_shuffle_daily_exact": True,
            "controls": receipts,
            "modules": {
                file.name: p.sha(file) for file in sorted(Path(__file__).parent.glob("*.py"))
            },
        },
    )


if __name__ == "__main__":
    run()
