"""In-memory checks for fixed delivery, alignment and development-only diagnostics."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from core.round40 import external as ext


def _source():
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02"] * 4),
            "instrument_id": ["b", "a", "c", "d"],
            "value": [3.0, -1.0, np.nan, 0.0],
        }
    )


def _bytes(frame):
    sink = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), sink, row_group_size=2)
    return sink.getvalue().to_pybytes()


def _delivery(monkeypatch, frame, *, corrupt=None):
    root = ext.ROOT.parent / "mock_values"
    content = _bytes(frame)
    checksum = sha256(content).hexdigest()
    files, expected, groups = {}, [], {"structure": [], "risk": []}
    for group, key, _ in ext.EXPECTED:
        expected.append((group, key, checksum))
        entries = groups[group]
        entries.append({"factor_id": key, "sha256": checksum})
        files[root / group / (key + ".parquet")] = content
    groups["risk"].append({"factor_id": "b" * 64, "sha256": "1" * 64})
    if corrupt == "manifest":
        groups["structure"][0]["sha256"] = "0" * 64
    if corrupt == "repeated":
        groups["risk"].append(groups["structure"][0])
    if corrupt == "bytes":
        files[next(iter(files))] = content + b"!"
    for group, entries in groups.items():
        files[root / group / "manifest.json"] = json.dumps(entries).encode()
    visited = []

    def checked(path, *, directory=False):
        if directory:
            return path
        visited.append(path)
        return SimpleNamespace(read_bytes=lambda: files[path])

    monkeypatch.setattr(ext, "EXPECTED", tuple(expected))
    monkeypatch.setattr(ext, "_readonly", checked)
    keys = pd.MultiIndex.from_product(
        [pd.to_datetime(["2020-01-02"]), ["a", "c", "b", "z"]], names=ext.KEY
    )
    return root, keys, visited


def test_alignment_exact_files_and_serializable_receipt(monkeypatch):
    root, keys, visits = _delivery(monkeypatch, _source())
    x, audit = ext.load_external(root, keys)
    assert x.index.equals(keys) and list(x) == ["cd3ec38b", "c5647e97", "295ee002"]
    assert len(visits) == len(set(visits)) == 5
    for name in x:
        np.testing.assert_equal(x[name].to_numpy(), [-1.0, np.nan, 3.0, np.nan])
        meta = audit["signals"][name]
        assert meta["matched_keys"] == 3 and meta["missing_keys"] == meta["null_values"] == 1
        assert meta["coverage"] == 0.5 and meta["finite_values"] == 2
    assert str(root) not in json.dumps(audit, allow_nan=False)
    with pytest.raises(ValueError, match="outside"):
        ext.load_external(ext.ROOT, keys)
    with pytest.raises(ValueError, match="unique"):
        ext.load_external(root, keys.append(keys[:1]))


@pytest.mark.parametrize(
    "case,reason",
    [
        ("manifest", "Unregistered"),
        ("bytes", "checksum"),
        ("repeated", "Repeated delivery"),
        ("dup", "Repeated signal key"),
        ("null", "Invalid signal key"),
        ("midday", "Invalid signal key"),
        ("numeric", "schema"),
        ("text", "schema"),
        ("extra", "columns"),
        ("inf", "Infinite"),
    ],
)
def test_bad_delivery_rejected(monkeypatch, case, reason):
    source = _source()
    if case == "dup":
        source.loc[3, "instrument_id"] = "b"
    elif case == "null":
        source.loc[3, "instrument_id"] = None
    elif case == "midday":
        source.loc[3, "date"] += pd.Timedelta(hours=1)
    elif case == "numeric":
        source["instrument_id"] = np.arange(4)
    elif case == "text":
        source["value"] = source.value.astype(str)
    elif case == "extra":
        source["unused"] = 0
    elif case == "inf":
        source.loc[3, "value"] = -np.inf
    root, keys, _ = _delivery(monkeypatch, source, corrupt=case)
    with pytest.raises(ValueError, match=reason):
        ext.load_external(root, keys)


@pytest.mark.parametrize("directory", [True, False])
@pytest.mark.parametrize("mode,link", [(0o666, False), (0o400, True)])
def test_readonly_check(directory, mode, link):
    node = SimpleNamespace(
        is_symlink=lambda: link,
        is_dir=lambda: directory,
        is_file=lambda: not directory,
        stat=lambda: SimpleNamespace(st_mode=mode),
    )
    with pytest.raises(ValueError, match="read-only"):
        ext._readonly(node, directory=directory)


def _case():
    days = pd.to_datetime(["2017-01-03", "2018-01-03", "2019-01-03", "2024-01-03"])
    index = pd.MultiIndex.from_product([days, list("abcdef")], names=ext.KEY)
    x = np.tile([-1.0, 0.0, 1.0, 2.0, -100.0, 100.0], len(days))
    raw = pd.DataFrame({k[:8]: x for _, k, _ in ext.EXPECTED}, index=index)
    raw["295ee002"] *= -1
    tradable = pd.Series(index.get_level_values(1) != "e", index=index)
    base = index.to_frame(index=False).assign(score=0.0)
    panel = pd.DataFrame({f: x for f in ext.FIVE_FEATURES}, index=index)
    panel[ext.TARGET] = np.tile([-0.11, -0.05, 0.02, 0.04, 0.5, -0.3], len(days))
    panel[ext.EXIT] = index.get_level_values(0) + pd.Timedelta(days=2)
    panel.loc[index.get_level_values(1) == "f", ext.EXIT] = pd.Timestamp("2024-01-01")
    return raw, base, tradable, panel


def test_no_direction_flip_or_future_leak(monkeypatch):
    raw, base, tradable, panel = _case()
    monkeypatch.setattr(ext, "_panel", lambda: panel)
    data = ext.audit_development(raw, base, tradable)
    assert data["eligible"] == 8 and data["eligible_days"] == 2
    scores = data["signals"]
    good = scores["c5647e97"]
    assert good["max_abs_spearman"] == pytest.approx(1.0)
    assert good["positive_years"] == 2 and good["positive_year_share"] == pytest.approx(2 / 6)
    assert good["mean_residual_rank_ic"] == pytest.approx(1.0)
    assert good["tail"]["safety_auc"] == 1.0
    assert good["tail"]["top2_avoidance_lift"] == 0.25
    assert good["top2_lift"] == pytest.approx(0.11)
    assert "tail" not in scores["cd3ec38b"]
    bad = scores["295ee002"]
    assert bad["direction"] == 1 and bad["tail"]["safety_auc"] == 0.0
    assert bad["tail"]["top2_avoidance_lift"] == -0.25
    assert bad["positive_years"] == 0 and bad["mean_residual_rank_ic"] == pytest.approx(-1.0)
    raw.loc[raw.index.get_level_values(0).year == 2024, :] = 1e9
    base.loc[base.signal_date.dt.year.eq(2017), "score"] = 2e4
    assert data == ext.audit_development(raw.iloc[::-1], base.iloc[::-1], tradable.iloc[::-1])
    json.dumps(data, allow_nan=False)


def test_no_valid_days_and_tied_auc(monkeypatch):
    raw, base, tradable, panel = _case()
    monkeypatch.setattr(ext, "_panel", lambda: panel)
    raw["cd3ec38b"] = 1.0
    raw.loc[raw.index.get_level_values(1) == "b", "c5647e97"] = -1.0
    stats = ext.audit_development(raw, base, tradable)
    structure = stats["signals"]["cd3ec38b"]
    assert structure["residual_days"] == 0 and structure["mean_residual_rank_ic"] is None
    assert stats["signals"]["c5647e97"]["tail"]["safety_auc"] == pytest.approx(2.5 / 3)
    json.dumps(stats, allow_nan=False)


def test_native_panel_reader_requests_only_mature_development(monkeypatch):
    _, _, _, panel = _case()

    def reader(path, columns, filters):
        assert Path(path) == ext.PANEL
        assert filters == [
            ("trade_date", ">=", ext.START),
            ("trade_date", "<=", ext.END),
            (ext.EXIT, "<=", ext.END),
        ]
        return panel.reset_index().rename(columns={"signal_date": "trade_date"})[columns]

    monkeypatch.setattr(pd, "read_parquet", reader)
    assert ext._panel().index.equals(panel.index)
