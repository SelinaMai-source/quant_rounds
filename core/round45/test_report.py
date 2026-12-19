"""Fail-closed tests for exposure controls and the precommitted acceptance gates."""

import pandas as pd
import pytest

from core.round45 import protocol, report, verify


def test_reconcile_requires_registered_keys_and_fixed_path():
    ledger = pd.DataFrame(protocol.tasks(), columns=["stage", "fee", "code"])
    ledger["domain"] = "one"
    ledger["signal_sha256"] = ledger.code
    ledger["risk_sha256"] = "reference"
    ledger["book"] = range(len(ledger))
    assert verify.reconcile(ledger) == 179
    with pytest.raises(ValueError, match="Missing or extra"):
        verify.reconcile(ledger.iloc[1:])
    ledger.loc[ledger.code.eq("R45_HF_W05_FIX"), "risk_sha256"] = "changed"
    with pytest.raises(ValueError, match="Fixed sizing"):
        verify.reconcile(ledger)


def test_no_promotion_on_impressive_first_phase_alone():
    name = "R45_HF_W05"
    phases = pd.DataFrame(
        {
            "code": name,
            "period": report.PHASES,
            "delta_return": [0.02, 0.05],
            "reset_wins": [5, 1],
            "delta_sharpe": 0.1,
            "delta_cagr": 0.01,
            "dsr": 0.95,
            "p_holm": 0.049,
        }
    )
    inputs = {
        "paired": phases,
        "metrics": phases.merge(pd.DataFrame({"fee": ["S1", "S2", "S3"]}), how="cross"),
        "permutation": phases.merge(
            pd.DataFrame({"risk": ["native", "fixed"]}), how="cross"
        ).assign(sharpe=0.8, median=0.7),
    }
    assert report.evaluate(name, inputs)["status"] == "ELIGIBLE_FOR_REVIEW"
    phases.loc[1, "p_holm"] = 0.05
    decision = report.evaluate(name, inputs)
    assert decision["status"] == "REJECT" and not decision["gates"]["stage2_holm"]
    phases.loc[1, "p_holm"] = 0.01
    inputs["permutation"].loc[3, "sharpe"] = 0.7
    assert not report.evaluate(name, inputs)["gates"]["stage2_fixed_above_null_median"]
