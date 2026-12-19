"""Read-only attribution after registration. Never imported by the search or by the model."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .native import CUT, HEADS, REF, SOURCE, require
from .screen import OUT, WORK
from .stats import PERIODS


def ranks(frame):
    ordered = frame.sort_values(
        ["signal_date", "score", "instrument_id"], ascending=[True, False, True]
    )
    idx = ordered.groupby("signal_date").cumcount() + 1
    return ordered.assign(position=idx).set_index(["signal_date", "instrument_id"]).position


def measure(original, alternative, target):
    """Compare two rankings on precisely the old second/third pair."""
    require(
        original.index.sort_values().equals(alternative.index.sort_values()),
        "Population changed",
    )
    x = pd.DataFrame(
        {
            "base": original,
            "new": alternative.reindex(original.index),
            "outcome": target.reindex(original.index),
        }
    )
    x = x.loc[x.base.le(3)]
    second = x.loc[x.base.eq(2)].droplevel(1)
    third = x.loc[x.base.eq(3)].droplevel(1)
    z = second.join(third, how="inner", rsuffix="_third")
    valid = z.dropna(subset=["outcome", "outcome_third"])
    valid = valid[valid.outcome != valid.outcome_third]
    ordered = valid.new < valid.new_third
    correct = valid.outcome > valid.outcome_third
    reversals = ~ordered
    return {
        "ranked_dates": int(x.base.eq(1).sum()),
        "first_changed": int((x.base.eq(1) & x.new.ne(1)).sum()),
        "different_top2_set": int(
            x.loc[x.base.le(2) & x.new.gt(2)].index.get_level_values(0).nunique()
        ),
        "valid_pairs": len(valid),
        "old_accuracy": correct.mean(),
        "new_accuracy": ordered.eq(correct).mean(),
        "order_reversals": int(reversals.sum()),
        "improvements": int((reversals & ~correct).sum()),
        "mistakes": int((reversals & correct).sum()),
        "reversal_mean_label_gain": (valid.outcome_third - valid.outcome)[reversals].mean(),
    }


def concentration(returns, reference):
    require(returns.index.equals(reference.index), "Mismatched calendars")
    logs = np.log1p(returns) - np.log1p(reference)
    yearly = logs.groupby(logs.index.year).sum()
    strongest = int(yearly.idxmax())
    return {
        "log_advantage": logs.sum(),
        "top3_log_contribution": logs.nlargest(3).sum(),
        "excluding_top3_days": logs.sum() - logs.nlargest(3).sum(),
        "excluding_bottom3_days": logs.sum() - logs.nsmallest(3).sum(),
        "strongest_year": strongest,
        "strongest_year_log": yearly.max(),
        "other_years_log": yearly.sum() - yearly.max() if len(yearly) > 1 else np.nan,
    }


def attribution():
    sig = WORK / "accounts/S0/signals"
    h = HEADS["ten"]
    scores = {
        p.name: ranks(pd.read_parquet(p / "pre_risk_fused.parquet"))
        for p in sorted(sig.iterdir())
        if p.is_dir()
    }
    registered = pd.read_csv(OUT / "multiple_testing_registry.csv")
    require(
        set(scores) == set(registered.loc[registered.primary_account, "trial"]),
        "Unregistered strategy",
    )
    allocation = pd.DataFrame(
        {
            code: pd.read_parquet(sig / code / "daily_risk.parquet")
            .set_index("signal_date")
            .allocation_multiplier
            for code in scores
        }
    )
    records = []
    for segment, (start, end) in PERIODS.items():
        last = min(pd.Timestamp(end, 12, 31), CUT)
        labels = pd.read_parquet(
            SOURCE / f"data/{h.name}_candidates.parquet",
            columns=["trade_date", "instrument_id", h.target],
            filters=[
                ("trade_date", ">=", pd.Timestamp(start, 1, 1)),
                ("trade_date", "<", last),
                (h.label_end_column, "<=", last),
            ],
        )
        y = labels.rename(columns={"trade_date": "signal_date"}).set_index(
            ["signal_date", "instrument_id"]
        )[h.target]

        def select(s, lo=start, hi=last):
            dates = s.index.get_level_values(0)
            return s[(dates.year >= lo) & (dates < hi)]

        old = select(scores[REF])
        state = select(allocation)
        require(state.notna().all().all(), "Missing risk day")
        stage = "stage2" if segment == "stage2" else "stage1"

        def daily(code, lo=start, hi=last, phase=stage):
            values = (
                pd.read_parquet(WORK / "accounts/S0/daily" / phase / "S0" / (code + ".parquet"))
                .set_index("trade_date")
                .daily_return
            )
            return values.loc[(values.index.year >= lo) & (values.index <= hi)]

        benchmark = daily(REF)
        for name, v in scores.items():
            records.append(
                {
                    "period": segment,
                    "code": name,
                    "risk_scale_changes": int(state[name].ne(state[REF]).sum()),
                    **concentration(daily(name), benchmark),
                    **measure(old, select(v), y),
                }
            )
    table = pd.DataFrame(records)
    table.to_csv(OUT / "boundary_attribution.csv", index=False)
    return table


if __name__ == "__main__":
    attribution()
