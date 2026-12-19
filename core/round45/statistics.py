"""Paired phase inference and predeclared within-day permutation controls.

The native books are the trial family. Frozen-risk replays hold the reference
multiplier path fixed and are counterfactuals, not additional deployable rules.
All performance and drawdown values are fractions. Drawdowns are positive losses.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from core.paths import RESULT_ROOT
from core.round27.io import write_json, write_text
from core.round44 import stats as prior

OUT = RESULT_ROOT / "round45"
REF = prior.REF
FEES, PRIMARY, PERIODS = prior.FEES, prior.PRIMARY, prior.PERIODS
COUNTS = {"RESID_LINEAR": 50, "R45_HF_W05": 10, "R45_HF_W10": 10}
NULLS = {
    name: tuple(f"{name}_N{i:02d}" for i in range(1, n + 1))
    for name, n in COUNTS.items()
}
TESTED = (*COUNTS, *(code for group in NULLS.values() for code in group))
NATIVE = (REF, *TESTED)
FIXED = tuple(code + "_FIX" for code in TESTED)
FAMILY = len(TESTED)
PREVIOUS = 229
PADDED = FAMILY + PREVIOUS
YEARS = tuple(range(2018, 2026))
FIELDS = ["trade_date", "total_asset", "daily_return", "trades", "wins"]


def _read_day(path):
    if not path.is_file():
        raise ValueError(f"Missing daily book for {'/'.join(path.parts[-3:])}")
    frame = pd.read_parquet(path, columns=FIELDS)
    frame["trade_date"] = pd.to_datetime(frame.trade_date, errors="raise")
    return frame


def _requests():
    """All registered stages, plus S0 annual cash starts and fixed-risk books."""
    for stage in PRIMARY:
        for fee in FEES:
            for code in NATIVE:
                yield code, stage, fee
        for code in FIXED:
            yield code, stage, "S0"
    for year in YEARS:
        for code in NATIVE:
            yield code, f"reset_{year}", "S0"


def _accounts(root):
    books = {}
    calendars = {}
    for code, stage, fee in _requests():
        day = _read_day(root / stage / fee / (code + ".parquet"))
        if code == REF and fee == "S0" and stage in PRIMARY:
            dates = pd.DatetimeIndex(day.trade_date)
            first, last = PERIODS[stage]
            if (dates.tz is not None or not dates.equals(dates.normalize())
                    or set(dates.year) != set(range(first, last + 1))):
                raise ValueError("Incorrect phase dates")
            if stage == "stage2" and dates.max() != prior.END:
                raise ValueError("Incorrect stage two cutoff")
            calendars[stage] = dates
            if stage == "stage1":
                calendars.update({f"reset_{year}": dates[dates.year == year] for year in YEARS})
        prior._validate(day, calendars[stage])
        books[code, stage, fee] = day
    return books


def _annual(books):
    """The continuous book carries positions across years within each phase."""
    yearly = [prior._annual(books, NATIVE, reset=False)]
    for year in (*YEARS, 2026):
        stage = "stage2" if year == 2026 else "stage1"
        table, _ = prior._comparison(books, (REF, *FIXED), stage, "S0", (year, year))
        fixed = table.iloc[1:]
        yearly.append(fixed.assign(
            year=year, is_partial=year == 2026,
            outcome=np.select([fixed.delta_return > prior.TIE, fixed.delta_return < -prior.TIE],
                              ["W", "L"], default="T"),
        ))
    return pd.concat(yearly, ignore_index=True)


def _inference(matrix):
    estimates = prior.paired(matrix, FAMILY)
    # Keep the observed cross-strategy dispersion. Earlier trials are not simulated.
    padded = pd.DataFrame([
        prior.dsr(matrix[row.code].to_numpy(), row.dispersion, PADDED)
        for row in estimates.itertuples()
    ])
    fields = ["dsr", "dsr_trials", "benchmark_daily_sr"]
    return estimates.join(padded[fields].add_suffix("_padded"))


def _adjust(tests):
    """One joint two-phase family per endpoint, never nested-slice p-values."""
    active = tests.period.isin(PRIMARY) & tests.code.ne(REF)
    index = pd.MultiIndex.from_frame(tests.loc[active, ["period", "code"]])
    if not index.is_unique or set(index) != {(p, c) for p in PRIMARY for c in TESTED}:
        raise ValueError("Incorrect paired trial family")
    full = prior._adjust(tests.copy(), FAMILY)
    padded = prior._adjust(tests.copy(), PADDED)
    fields = ["holm_size", "p_holm", "p_sharpe_holm"]
    return full.join(padded[fields].add_suffix("_padded"))


def _periods(books, resets):
    metrics, tests = [], []
    for period, span in PERIODS.items():
        stage = period if period in PRIMARY else "stage1"
        observed = resets.loc[resets.year.between(*span)]
        outcomes = pd.crosstab(observed.code, observed.outcome)
        outcomes = outcomes.reindex(columns=["W", "L", "T"], fill_value=0)
        outcomes.columns = ["reset_wins", "reset_losses", "reset_ties"]
        for fee in FEES:
            report, matrix = prior._comparison(books, NATIVE, stage, fee, span)
            report["period"] = period
            if fee == "S0":
                report = report.join(outcomes, on="code")
                tests.append(report.merge(_inference(matrix), on="code", validate="one_to_one"))
                fixed, _ = prior._comparison(books, (REF, *FIXED), stage, fee, span)
                metrics.append(fixed.iloc[1:].assign(period=period))
            metrics.append(report)
    return pd.concat(metrics, ignore_index=True), _adjust(pd.concat(tests, ignore_index=True))


def _null_summary(sharpe, draws):
    """Worst tied rank includes the observation itself. No missing null is dropped."""
    x = np.asarray(draws, dtype=float)
    if x.ndim != 1 or not len(x):
        raise ValueError("Expected a nonempty permutation sample")
    n = len(x)
    reported = {"sharpe": sharpe, "n_null": n, "n_valid": int(np.isfinite(x).sum())}
    if not np.isfinite(sharpe) or not np.isfinite(x).all():
        fields = ("rank", "percentile", "p_perm", "n_equal", "n_greater", "minimum",
                  "q25", "median", "q75", "maximum", "iqr", "mean")
        return {**reported, **dict.fromkeys(fields, np.nan), "status": "UNDEFINED_SHARPE"}
    equal, greater = int((x == sharpe).sum()), int((x > sharpe).sum())
    rank = 1 + equal + greater
    q25, median, q75 = np.quantile(x, [.25, .50, .75])
    return {
        **reported, "status": "OK", "rank": rank,
        "percentile": 100 * (n + 1 - rank) / n, "p_perm": rank / (n + 1),
        "n_equal": equal, "n_greater": greater, "minimum": x.min(), "q25": q25,
        "median": median, "q75": q75, "maximum": x.max(), "iqr": q75 - q25,
        "mean": x.mean(),
    }


def _controls(metrics, label):
    rows, paths = [], []
    for period, frame in metrics.loc[metrics.fee == "S0"].groupby(label, sort=False):
        by_code = frame.set_index("code", verify_integrity=True)
        if set(by_code.index) != {*NATIVE, *FIXED}:
            raise ValueError("Incomplete S0 permutation family")
        for risk, suffix in (("native", ""), ("fixed", "_FIX")):
            for name, codes in NULLS.items():
                point = by_code.at[name + suffix, "sharpe"]
                null = by_code.loc[[code + suffix for code in codes], "sharpe"]
                rows.append({
                    "code": name, label: period, "fee": "S0", "risk": risk,
                    **_null_summary(point, null),
                })
        # This identity holds in arithmetic return points. It is not log attribution.
        ref = by_code.at[REF, "net_return"]
        for code in TESTED:
            ordinary = by_code.at[code, "net_return"]
            fixed = by_code.at[code + "_FIX", "net_return"]
            paths.append({
                "code": code, "period": str(period), "native_return": ordinary,
                "fixed_return": fixed, "ref_return": ref, "fixed_minus_ref": fixed - ref,
                "native_minus_fixed": ordinary - fixed, "native_minus_ref": ordinary - ref,
            })
    return pd.DataFrame(rows), pd.DataFrame(paths)


def _method():
    return {
        "periods": PERIODS, "partial_year_end": str(prior.END.date()),
        "daily_books": sum(1 for _ in _requests()), "nulls": COUNTS,
        "family_size": FAMILY, "holm_size_each_endpoint": 2 * FAMILY,
        "earlier_trials_per_phase": PREVIOUS, "family_size_padded": PADDED,
        "holm_size_padded_each_endpoint": 2 * PADDED,
        "primary": "One-sided Bartlett HAC(20) for positive mean paired daily log growth.",
        "supplement": "Centered upper-tail bootstrap for annual Sharpe differences. Count undefined draws against rejection and add one.",
        "holm": "Separate endpoints across both phases at S0. Sensitivity pads each phase with earlier p-values of one. Other fees, carry slices, fixed-risk paths and permutation summaries are diagnostic.",
        "sampling": {
            "scheme": "paired circular blocks", "sessions": prior.BLOCK,
            "draws": prior.DRAWS, "seed": prior.SEED,
            "interval": "95% equal-tailed percentiles",
            "minimum_p_sharpe": 1 / (prior.DRAWS + 1),
            "minimum_p_sharpe_holm": 2 * FAMILY / (prior.DRAWS + 1),
            "minimum_p_sharpe_holm_padded": 2 * PADDED / (prior.DRAWS + 1),
        },
        "dsr": "Absolute daily Sharpe adjusted for skew and Pearson kurtosis. S0 dispersion includes the reference and native books and is floored at one null standard error. Sensitivity raises only the trial count. Neither DSR tests relative improvement.",
        "metrics": "Cash starts include day one at zero. CAGR uses 365.25 calendar days. Carry slices retain the first return from the prior close. Positive drawdown is a loss magnitude. Trades and net wins count by exit date.",
        "resets": "Independent S0 cash starts through 2025. Stage two is a separate partial-year cash start. Reset ties use 1e-11 absolute return tolerance.",
        "permutation": "Sharpe versus corresponding S0 shuffles, separately by risk policy. Percentile is 100 times the strictly lower null fraction. Worst tied rank is 1 plus the number of nulls at least as high. Upper one-sided randomization p is rank divided by one plus the null count. Undefined Sharpe invalidates the comparison. IQR uses linear quantiles.",
        "counterfactual": "Native minus reference equals fixed minus reference plus native minus fixed in net return points. The latter captures all downstream path changes from recomputing risk. Annual rows use continuous books. Ties are not identified by this identity.",
    }


def run(out: Path = OUT):
    """Read only the registered daily books and publish aggregate statistics."""
    out = Path(out)
    books = _accounts(out / "private" / "accounts" / "daily")
    resets = prior._annual(books, NATIVE, reset=True)
    yearly = _annual(books)
    metrics, paired = _periods(books, resets)
    permutation, phases = _controls(metrics, "period")
    annual, years = _controls(yearly, "year")
    tables = {
        "metrics": metrics, "paired": paired, "resets": resets, "yearly": yearly,
        "permutation": permutation, "permutation_yearly": annual,
        "counterfactual": pd.concat([phases, years], ignore_index=True),
    }
    for name, table in tables.items():
        write_text(out / (name + ".csv"), table.to_csv(index=False))
    write_json(out / "stats_method.json", _method())
    return tables
