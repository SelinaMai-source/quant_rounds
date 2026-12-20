"""Synthetic account and post-run attribution checks."""

import pandas as pd
import pytest

from core.round44.native import REF
from core.round46 import diagnostics as diag
from core.round46 import protocol as p
from core.round46 import verify


def test_account_identity_and_fixed_risk():
    ledger = pd.DataFrame(p.tasks(), columns=["stage", "fee", "code"])
    ledger["book"] = range(len(ledger))
    ledger["risk_sha256"] = "baseline"
    ledger["signal_sha256"] = ledger.code.mask(ledger.code.str.endswith("_ALLNAN"), REF)
    ledger["domain"] = "one"
    verify.reconcile(ledger)
    with pytest.raises(ValueError, match="Book set"):
        verify.reconcile(ledger.iloc[1:])
    ledger.loc[ledger.code.eq(p.PAIR + "_FIX"), "risk_sha256"] = "changed"
    with pytest.raises(ValueError, match="Fixed"):
        verify.reconcile(ledger)


def test_best_three_use_only_prior_path_and_common_days():
    days = pd.date_range("2026-01-04", periods=5)
    a = pd.DataFrame({1: "A", 2: "B"}, index=days)
    b = a.iloc[:-1].copy()
    b.iloc[0, 0] = "C"
    base = (pd.Series(0.0, index=days), a)
    items = {
        REF: base,
        diag.PRIOR[0]: (pd.Series([0.1, 0.2, 0.3, 0, 0], index=days), a),
        diag.PRIOR[1]: base,
        p.PAIR: (pd.Series([0.0, 0.0, 0.0, 0.8, 0.6], index=days), b),
    }
    row = diag.describe(2026, items)[-1]
    assert row["log_delta_on_prior_best_three"] == 0
    assert row["log_delta_other_dates"] > 0
    assert row["r7_rank_changes"] == 1 and row["r7_active_mismatch"] == 1
