"""Small adversarial deliveries and registration integrity checks."""

import csv
import io
import json

import numpy as np
import pandas as pd
import pytest

from core.round40.contract import KEY, PERIODS, digest, read

from .external import inspect, load
from .native import shuffled
from .registry import DESIGNS, MANIFEST, REGISTRY, TRIALS, registry


@pytest.fixture
def delivery(tmp_path, monkeypatch):
    # The project test runner may itself set basetemp inside the checkout.
    monkeypatch.setattr("core.round42.external.ROOT", tmp_path / "checkout")
    d = tmp_path / "sealed"
    d.mkdir()
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(PERIODS["full"]),
            "instrument_id": ["1", "2"],
            "value": [-0.25, 0.45],
        }
    )
    key = "a" * 16
    path = d / (key + ".parquet")
    frame.to_parquet(path, index=False)
    path.chmod(0o444)
    receipt = d / "manifest.json"
    receipt.write_text(
        json.dumps(
            {
                "version": 1,
                "columns": list(frame),
                "origin": "daily_close",
                "orientation": "positive training IC rank",
                "train_end": "2021-12-31",
                "validation_end": "2023-12-31",
                "transport_attempts": 1,
                "candidate_attempts": 1,
                "files": [
                    {
                        "id": key,
                        "file": path.name,
                        "sha256": digest(path),
                        "rows": 2,
                        "finite": 2,
                        "first": PERIODS["full"][0],
                        "last": PERIODS["full"][1],
                        "verified_overlap": 1,
                    }
                ],
            }
        )
    )
    receipt.chmod(0o444)
    d.chmod(0o500)
    try:
        yield d, path
    finally:
        d.chmod(0o700)


def test_target_never_reads_later_values(delivery):
    d, _ = delivery
    receipt = inspect(d)
    whole = load(d, receipt)
    idx = pd.MultiIndex.from_product([[pd.Timestamp("2018-01-02")], ["1", "2"]], names=KEY)
    target = load(d, receipt, idx)
    assert target.iloc[0, 0] == -0.25 and np.isnan(target.iloc[1, 0])
    with pytest.raises(ValueError, match="development"):
        load(d, receipt, whole.index)


def test_tamper_or_write_access_rejected(delivery):
    d, path = delivery
    receipt = inspect(d)
    path.chmod(0o600)
    with pytest.raises(ValueError, match="Unsealed"):
        inspect(d)
    df = pd.read_parquet(path)
    df.value *= -1
    df.to_parquet(path, index=False)
    path.chmod(0o444)
    with pytest.raises(ValueError, match="Invalid data"):
        load(d, receipt)


def test_sealed_directory_and_traversal(delivery):
    d, _ = delivery
    file = d / "manifest.json"
    doc = read(file)
    doc["files"][0]["file"] = "../anything.parquet"
    file.chmod(0o600)
    file.write_text(json.dumps(doc))
    file.chmod(0o444)
    with pytest.raises(ValueError, match="identifier"):
        inspect(d)


def test_shuffle_reproducible_same_date_joint():
    keys = pd.MultiIndex.from_product(
        [pd.date_range("2018-01-02", periods=5), list("abcd")], names=KEY
    )
    x = pd.DataFrame({"x": np.arange(20), "y": -np.arange(20)}, index=keys)
    y = shuffled(x)
    assert y.equals(shuffled(x)) and not y.equals(x)
    assert (y.x == -y.y).all()
    for d, g in y.groupby(level=0):
        assert sorted(g.x) == list(x.loc[d].x)


def test_registered_design_and_trial_count():
    spec = read(MANIFEST)
    assert digest(REGISTRY) == spec["registry_sha256"]
    assert registry(spec["external"]) == REGISTRY.read_text()
    rows = list(csv.DictReader(io.StringIO(REGISTRY.read_text())))
    assert sum(int(r["counted_in_dsr"]) for r in rows) == TRIALS == 246
    assert spec["designs"] == DESIGNS and len(spec["external"]["factors"]) == 13
    assert spec["baseline"] == "R7_FS01122_DUAL90_10_CLEAN"
    assert not spec["AUTO_PROMOTE"] and not spec["PRODUCTION_CONFIG_CHANGED"]
    assert (
        digest(MANIFEST) == read(MANIFEST.with_name("development_lock.json"))["manifest_sha256"]
    )


def test_cannot_infer_blocked_from_absent_ledger(tmp_path):
    from .accept import membership
    from .registry import REF, REL, SLEEVE, A, B

    for c in [REF, *REL, SLEEVE]:
        (tmp_path / c).mkdir()
    plans = {
        A: {"status": "READY", "selected": ["one"]},
        B: {"status": "BLOCKED", "selected": []},
    }
    with pytest.raises(ValueError, match="Account set"):
        membership(tmp_path, plans)
    (tmp_path / B).mkdir()
    with pytest.raises(ValueError, match="Account set"):
        membership(tmp_path, plans)
