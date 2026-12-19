"""Read fixed signal deliveries and audit their direction on mature development data."""

from __future__ import annotations

import json
import re
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from core.round7.contract import FIVE_FEATURES, TEN_HEAD
from core.round40.contract import KEY, PANEL, PERIODS

ROOT = Path(__file__).resolve().parents[2]
START, END = map(pd.Timestamp, PERIODS["dev"])
YEARS = range(2018, 2024)
TARGET, EXIT = TEN_HEAD.target, TEN_HEAD.label_end_column
EXPECTED = (
    (
        "structure",
        "cd3ec38b57e47749cc285dafd907afed1acb6f744297d12aa2d14ad5138ddfd0",
        "35e80a8ebb5e88e86cb245322a1a0f028b12a812934748ffaacb87d0f1af0c67",
    ),
    (
        "risk",
        "c5647e975726ca26d37aae972394c7fa6d24148ff2e1a6db33252f546ff9360f",
        "9fec3baee11f439ef7573d4c0115f737011f39d038e9c394333c0c9e20779c5e",
    ),
    (
        "risk",
        "295ee00221cfbc70554fa2fc0eb96ca60a55f2357a74ea0f85df054327e37b31",
        "08c464378fff5d5c9ad5747578755974480b0b65305829f7a96cbe5626e7453c",
    ),
)


def _check(ok, error):
    if not ok:
        raise ValueError(error)


def _keys(index):
    _check(
        isinstance(index, pd.MultiIndex)
        and list(index.names) == KEY
        and len(index) > 0
        and index.is_unique,
        "Required a non-empty, unique signal-date and instrument index",
    )
    dates, ids = (index.get_level_values(k) for k in KEY)
    _check(
        isinstance(dates, pd.DatetimeIndex)
        and dates.tz is None
        and not dates.hasnans
        and dates.equals(dates.normalize())
        and pd.api.types.infer_dtype(ids, skipna=False) == "string"
        and not (ids.str.strip() == "").any(),
        "Invalid candidate key",
    )


def _readonly(path, *, directory=False):
    _check(
        not path.is_symlink()
        and (path.is_dir() if directory else path.is_file())
        and not path.stat().st_mode & 0o222,
        "Expected a non-symlink read-only directory or file",
    )
    return path


def _manifest(directory, group, seen):
    folder = _readonly(directory / group, directory=True)
    content = _readonly(folder / "manifest.json").read_bytes()
    rows = json.loads(content)
    _check(isinstance(rows, list), "Expected a list in the manifest")
    records = {}
    for row in rows:
        _check(
            isinstance(row, dict)
            and set(row) == {"factor_id", "sha256"}
            and all(
                isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s) for s in row.values()
            ),
            "Invalid manifest record",
        )
        key = row["factor_id"]
        _check(key not in seen, "Repeated delivery identifier")
        seen.add(key)
        records[key] = row["sha256"]
    return records, sha256(content).hexdigest()


def _read_signal(path, expected, keys):
    # Check and decode the very same bytes. Only the selected file is opened.
    content = _readonly(path).read_bytes()
    _check(sha256(content).hexdigest() == expected, "Value checksum mismatch")
    source = pa.BufferReader(content)
    schema = pq.read_schema(source)
    _check(schema.names == ["date", "instrument_id", "value"], "Invalid value columns")
    date, instrument, value = (field.type for field in schema)
    _check(
        (pa.types.is_date(date) or (pa.types.is_timestamp(date) and date.tz is None))
        and (pa.types.is_string(instrument) or pa.types.is_large_string(instrument))
        and (pa.types.is_floating(value) or pa.types.is_integer(value)),
        "Invalid value schema",
    )
    source.seek(0)
    table = pq.read_table(source, read_dictionary=["instrument_id"])
    data = table.to_pandas(ignore_metadata=True)
    del source, content, table
    day = pd.DatetimeIndex(data.date)
    ids = data.instrument_id
    _check(
        len(day)
        and not day.hasnans
        and day.equals(day.normalize())
        and not ids.isna().any()
        and not ids.str.strip().eq("").any(),
        "Invalid signal key",
    )
    idx = pd.MultiIndex.from_arrays([day, ids], names=KEY)
    _check(idx.is_unique, "Repeated signal key")
    values = data.value.to_numpy(dtype=float, na_value=np.nan)
    _check(not np.isinf(values).any(), "Infinite signal")
    positions = idx.get_indexer(keys)
    found = positions >= 0
    _check(found.any(), "No matching candidate keys")
    aligned = np.full(len(keys), np.nan)
    aligned[found] = values[positions[found]]
    valid = np.isfinite(aligned)
    _check(valid.any(), "No finite matched values")
    return aligned, {
        "rows": len(data),
        "first_date": day.min().date().isoformat(),
        "last_date": day.max().date().isoformat(),
        "matched_keys": int(found.sum()),
        "missing_keys": int((~found).sum()),
        "null_values": int((found & ~valid).sum()),
        "finite_values": int(valid.sum()),
        "coverage": float(valid.mean()),
    }


def load_external(directory: Path, keys: pd.MultiIndex) -> tuple[pd.DataFrame, dict]:
    """Return raw signals in caller order, retaining unmatched and null observations as NaN."""
    _keys(keys)
    directory = Path(directory)
    _check(
        not directory.resolve().is_relative_to(ROOT), "Delivery must be outside this checkout"
    )
    manifests, digests, seen = {}, {}, set()
    aligned, audit = pd.DataFrame(index=keys), {}
    try:
        _readonly(directory, directory=True)
        for group, key, expected in EXPECTED:
            if group not in manifests:
                manifests[group], digests[group] = _manifest(directory, group, seen)
            _check(
                manifests[group].get(key) == expected, "Unregistered or changed selected signal"
            )
            name = key[:8]
            vector, details = _read_signal(
                directory / group / (key + ".parquet"), expected, keys
            )
            aligned[name] = vector
            audit[name] = {"group": group, "factor_id": key, "sha256": expected, **details}
    except OSError:
        raise ValueError("Unable to read the selected delivery") from None
    return aligned, {"candidate_keys": len(keys), "manifest_sha256": digests, "signals": audit}


def _panel():
    frame = pd.read_parquet(
        PANEL,
        columns=["trade_date", "instrument_id", *FIVE_FEATURES, TARGET, EXIT],
        filters=[("trade_date", ">=", START), ("trade_date", "<=", END), (EXIT, "<=", END)],
    ).rename(columns={"trade_date": "signal_date"})
    return frame.set_index(KEY, verify_integrity=True)


def _mean(values):
    return float(values.mean()) if values.notna().any() else None


def _correlation(frame, name):
    """Daily Spearman on pairwise-observed names. Ties receive average ranks."""
    both = frame[["signal", name]].dropna()
    ranked = both.groupby(level=0).rank()
    ranks = ranked - ranked.groupby(level=0).transform("mean")
    energy = ranks.pow(2).groupby(level=0).sum()
    cov = (ranks.signal * ranks[name]).groupby(level=0).sum(min_count=3)
    return (cov / np.sqrt(energy.signal * energy[name]).replace(0, np.nan)).dropna()


def _tail(frame, top):
    """Higher raw value is the fixed safety direction. The target is an exit-rule label."""
    loss = frame[TARGET].lt(-0.05)
    counts = loss.groupby(level=0).agg(["sum", "size"])
    bad, safe = counts["sum"], counts["size"] - counts["sum"]
    ranks = frame.signal.groupby(level=0).rank(method="average")
    u = ranks.where(~loss).groupby(level=0).sum() - safe * (safe + 1) / 2
    auc = (u / (bad * safe).replace(0, np.nan)).dropna()
    top_loss = loss.loc[top].groupby(level=0).mean()
    all_loss = bad / counts["size"]
    return {
        "event": "label_exit_rule_net < -0.05",
        "days": len(all_loss),
        "mixed_days": len(auc),
        "safety_auc": _mean(auc),
        "universe_tail_rate": _mean(all_loss),
        "top2_tail_rate": _mean(top_loss),
        "top2_avoidance_lift": _mean(all_loss - top_loss),
    }


def _one(dev, name, risk):
    x = dev.dropna(subset=[name]).rename(columns={name: "signal"})
    names = x.signal.groupby(level=0)
    x = x[names.transform("size").ge(3) & names.transform("nunique").gt(1)]
    features = pd.Series({f: _correlation(x, f).mean() for f in FIVE_FEATURES})
    residual = _correlation(x, "residual")
    annual = residual.groupby(residual.index.year).mean().reindex(YEARS)
    # Already sorted by date and ID. Smaller IDs take precedence when scores tie.
    ranks = x[["signal", "score"]].groupby(level=0).rank(method="first", ascending=False)
    top = ranks.signal.le(2)
    lift = (
        x.loc[top, TARGET].groupby(level=0).mean()
        - x.loc[ranks.score.le(2), TARGET].groupby(level=0).mean()
    )
    result = {
        "direction": 1,
        "matched": len(x),
        "residual_days": len(residual),
        "max_abs_spearman": float(features.abs().max()) if features.notna().any() else None,
        "worst_feature": features.abs().idxmax() if features.notna().any() else None,
        "features_measured": int(features.notna().sum()),
        "mean_residual_rank_ic": _mean(residual),
        "annual_residual_rank_ic": {
            str(y): float(v) if pd.notna(v) else None for y, v in annual.items()
        },
        "positive_years": int(annual.gt(0).sum()),
        "positive_year_share": float(annual.gt(0).mean()),
        "correlation_below_half": bool(features.notna().all() and features.abs().max() < 0.5),
        "positive_in_at_least_five_years": bool(annual.gt(0).sum() >= 5),
        "top2_lift": _mean(lift),
    }
    if risk:
        result["tail"] = _tail(x, top)
    return result


def audit_development(raw: pd.DataFrame, base: pd.DataFrame, tradable: pd.Series) -> dict:
    """Summarize three fixed signals on mature tradable OOF keys without fitting or flipping."""
    _keys(raw.index)
    _keys(tradable.index)
    names = [k[:8] for _, k, _ in EXPECTED]
    _check(
        list(raw.columns) == names and pd.api.types.is_bool_dtype(tradable),
        "Invalid signal or mask schema",
    )
    days = raw.index.get_level_values("signal_date")
    values = raw.loc[(days >= START) & (days <= END)]
    scores = base.loc[base.signal_date.between(START, END), [*KEY, "score"]].set_index(
        KEY, verify_integrity=True
    )
    _keys(scores.index)
    _check(
        scores.index.isin(values.index).all()
        and values.index.isin(tradable.index).all()
        and scores.score.notna().all()
        and np.isfinite(scores.score).all()
        and not np.isinf(values.to_numpy(dtype=float)).any(),
        "Missing development keys or invalid scores",
    )
    panel = _panel()
    dev = scores.join(panel, how="inner").join(values).sort_index()
    dev = dev.loc[
        tradable.reindex(dev.index).fillna(False) & dev[EXIT].le(END) & dev[TARGET].notna()
    ].copy()
    _check(
        len(dev) and np.isfinite(dev[TARGET]).all(), "Empty or invalid eligible observations"
    )
    dev["residual"] = dev[TARGET] - dev.score
    return {
        "development": [str(START.date()), str(END.date())],
        "eligible": len(dev),
        "eligible_days": int(dev.index.get_level_values(0).nunique()),
        "direction": "Higher values rank first. No sign adjustment.",
        "residual": "label_exit_rule_net minus pre-risk OOF score",
        "diagnostic_only": True,
        "signals": {k[:8]: _one(dev, k[:8], group == "risk") for group, k, _ in EXPECTED},
    }
