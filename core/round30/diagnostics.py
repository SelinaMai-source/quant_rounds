"""Measure the fixed signals independently of the account selection."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd

from core.round27.io import write_json
from core.round28.analysis import partial_daily, spearman
from core.round28_1.diagnostics import tie_quintile
from core.stock_readonly import sha256_file

from .contract import CONTROLS, COSTS, DIRECTIONS, E0, ECONOMIC, EXPERIMENTS, MATURITY, NEW, STAGES, TARGET
from .inputs import KEYS
from core.paths import FS00263_FEATURES


def rank_ic(pairs, minimum):
    if len(pairs) < minimum or pairs.iloc[:, 0].nunique() < 2 or pairs.iloc[:, 1].nunique() < 2:
        return np.nan
    ranked = pairs.rank().to_numpy()
    return float(np.corrcoef(ranked.T)[0, 1])


def daily_evidence(data, stage, pool):
    daily, shape, absent = [], [], []
    status = dict(zip(NEW.values(), ("n1_status", "n2_status", "n3_status"), strict=True))
    for day, block in data.groupby("trade_date", sort=True):
        for code, factor in EXPERIMENTS.items():
            if factor is None:
                continue
            controls = ("e0_oof", *CONTROLS.get(factor, tuple(FS00263_FEATURES)))
            rows = block[[factor, TARGET]].dropna()
            observed = block[factor].dropna()
            common = block[[factor, TARGET, *controls]].dropna()
            entry = {"stage": stage, "pool": pool, "experiment": code, "trade_date": day}
            q = np.quantile(observed.to_numpy(), [.01,.50,.99]) if len(observed) else (np.nan,)*3
            daily.append({**entry, "rows":len(block), "observed":len(observed), "raw_pairs":len(rows),
                          "common_pairs":len(common), "raw_ic":rank_ic(rows, 5),
                          "raw_common_ic":rank_ic(common[[factor, TARGET]], max(8, 5 + len(controls))),
                          "conditional_ic":partial_daily(common, factor, TARGET, list(controls)),
                          "tie_rows":int(observed.duplicated(keep=False).sum()), "zero_rows":int(observed.eq(0).sum()),
                          "q01":q[0], "median":q[1], "q99":q[2]})
            if factor in status:
                reasons = block.loc[block[factor].isna(), status[factor]].fillna("NOT_APPLICABLE_TO_PRE_2015").value_counts()
                absent.extend({**entry, "reason":reason, "rows":int(n)} for reason, n in reasons.items())
            elif len(observed) < len(block):
                absent.append({**entry, "reason":"FROZEN_SOURCE_FACTOR_NAN", "rows":len(block)-len(observed)})
            if len(rows) < 5 or rows[factor].nunique() < 2:
                continue
            direction = DIRECTIONS.get(factor, 1)
            for bucket, group in rows.groupby(tie_quintile(rows[factor], direction)):
                shape.append({**entry, "bin":str(bucket), "rows":len(group), "mean_label":group[TARGET].mean()})
            aligned = rows[factor] * direction
            tail = rows.loc[aligned.ge(aligned.nlargest(2).min())]
            shape.append({**entry, "bin":"TOP2_TIE_INCLUSIVE", "rows":len(tail), "mean_label":tail[TARGET].mean()})
    return daily, shape, absent


def fill_coverage(root, factors):
    rows = []
    for stage in STAGES:
        for fee in COSTS:
            for code, feature in EXPERIMENTS.items():
                if feature is None:
                    continue
                book = root/stage/"books"/fee/code
                orders = pd.read_parquet(book/"orders.parquet")
                trades = pd.read_parquet(book/"trades.parquet", columns=["signal_date","instrument_id","net_pnl"])
                keys = ["signal_date","instrument_id"]
                buy = orders.loc[orders["side"].eq("buy"), keys+["status"]].merge(
                    factors[KEYS+[feature]].rename(columns={"trade_date":"signal_date"}), on=keys, how="left", validate="one_to_one")
                buy = buy.merge(trades, on=keys, how="left", validate="one_to_one")
                buy["year"] = buy["signal_date"].dt.strftime("%Y")
                buy["month"] = buy["signal_date"].dt.strftime("%Y-%m")
                for field in ("stage","year","month"):
                    groups = [("all", buy)] if field=="stage" else buy.groupby(field, sort=True)
                    for period, group in groups:
                        filled = group["status"].eq("FILLED")
                        available = group[feature].notna()
                        rows.append({"stage":stage, "fee":fee, "experiment":code, "granularity":field, "period":period,
                                     "plans":len(group), "plans_covered":int(available.sum()),
                                     "filled":int(filled.sum()), "filled_covered":int((filled & available).sum()),
                                     "closed":int(group["net_pnl"].notna().sum()),
                                     "closed_covered":int((group["net_pnl"].notna() & available).sum()),
                                     "closed_pnl_covered":group.loc[available, "net_pnl"].sum()})
    return pd.DataFrame(rows)


def evidence(project, root):
    output = root/"factors"
    c = pd.read_parquet(root/"private/diagnostic_panel.parquet")
    scores = pd.read_parquet(root/"private/scopes"/f"{E0}.parquet").rename(columns={"signal_date":"trade_date","score":"e0_oof"})
    c = c.merge(scores, on=KEYS, how="left", validate="one_to_one")
    related = project/"result/round21_2/data/factor_panel.parquet"
    external = ["r21_j2_preboard_px_vwap20","r21_j3_preboard_high_prox","r21_j4_prior_ret_per_turnover"]
    if related.exists():
        extra = pd.read_parquet(related, columns=KEYS+external)
        extra["trade_date"] = pd.to_datetime(extra["trade_date"])
        c = c.merge(extra, on=KEYS, how="left", validate="one_to_one")
    else:
        external = []
    daily, shape, missing, correlations, tasks = [], [], [], [], []
    nearby = [f for f in ECONOMIC.values() if f not in NEW.values()] + external
    for stage, (start, end) in STAGES.items():
        all_rows = c.loc[c["trade_date"].between(start,end)].copy()
        all_rows.loc[all_rows[MATURITY].isna() | all_rows[MATURITY].gt(end), TARGET] = np.nan
        for pool, data in (("FULL_V1_CANDIDATES", all_rows), ("SCORED_V1", all_rows.loc[all_rows["e0_oof"].notna()])):
            tasks.append((data,stage,pool))
            year_or_month = "%Y" if start.startswith("2018") else "%Y-%m"
            for period, block in [("all", data), *data.groupby(data["trade_date"].dt.strftime(year_or_month))]:
                for code, factor in ECONOMIC.items():
                    controls = dict.fromkeys([*FS00263_FEATURES, "e0_oof", *CONTROLS.get(factor, ()), *nearby])
                    if factor == "r30_rskew_d":
                        controls["h6_weighted_close_skew"] = None
                    for other in (x for x in controls if x != factor):
                        pairs = block[[factor, other]].dropna()
                        correlations.append({"stage":stage, "pool":pool, "period":period, "experiment":code, "compare":other,
                                             "pairs":len(pairs), "pooled_spearman":spearman(pairs[factor],pairs[other])})
    with ProcessPoolExecutor(max_workers=len(tasks),mp_context=get_context("fork")) as workers:
        results = [workers.submit(daily_evidence,*task) for task in tasks]
        for submitted in results:
            d, q, m = submitted.result()
            daily.extend(d)
            shape.extend(q)
            missing.extend(m)
    d, q, m = pd.DataFrame(daily), pd.DataFrame(shape), pd.DataFrame(missing)
    base = ["stage","pool","experiment"]
    for granularity in ("stage", "year", "month"):
        index = base.copy()
        if granularity != "stage":
            index.append("period")
            for frame in (d,q,m):
                frame["period"] = frame["trade_date"].dt.strftime("%Y" if granularity=="year" else "%Y-%m")
        summary = d.groupby(index).agg(
            rows=("rows","sum"), observed=("observed","sum"), raw_pairs=("raw_pairs","sum"), conditional_pairs=("common_pairs","sum"),
            raw_ic=("raw_ic","mean"), raw_days=("raw_ic","count"), raw_common_ic=("raw_common_ic","mean"),
            common_ic_days=("raw_common_ic","count"), conditional_ic=("conditional_ic","mean"), conditional_days=("conditional_ic","count"),
            tie_rows=("tie_rows","sum"), zero_rows=("zero_rows","sum"), mean_daily_q01=("q01","mean"),
            mean_daily_median=("median","mean"), mean_daily_q99=("q99","mean")).reset_index()
        summary["coverage"] = summary["observed"] / summary["rows"]
        summary["tie_share"] = summary["tie_rows"] / summary["observed"]
        summary["zero_share"] = summary["zero_rows"] / summary["observed"]
        summary.to_csv(output/f"factor_evidence_{granularity}.csv", index=False)
        q.groupby(index+["bin"]).agg(rows=("rows","sum"),days=("trade_date","size"),
                                      mean_equal_day_label=("mean_label","mean")).to_csv(output/f"quintiles_{granularity}.csv")
        m.groupby(index+["reason"])["rows"].sum().to_csv(output/f"missing_{granularity}.csv")
    d.drop(columns="period").to_csv(output/"daily_factor_evidence.csv", index=False)
    pd.DataFrame(correlations).to_csv(output/"redundancy.csv", index=False)
    f = pd.read_parquet(output/"factors.parquet")
    fill_coverage(root, f).to_csv(output/"account_factor_coverage.csv", index=False)
    write_json(root/"audit/diagnostic_evidence.json", {"status":"COMPLETE","phase_end_maturity_checked":True,
        "rank_ic":"daily Spearman, minimum five; average ties",
        "conditional_ic":"rank residuals using preregistered controls, common support compared separately",
        "daily_source_rows":len(d), "h6_scope":"archived Hermes VWCS only, descriptive correlation, no verified PIT or reconstruction", "fold_coverage":"audit/matched_folds.csv", "related_legacy_source":sha256_file(related) if related.exists() else None})
