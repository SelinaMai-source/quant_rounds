"""Freeze the audited source and exactly two new budget counterfactuals."""

BASE = "3577edc586b685fe39803d072d56d790086069d4"
REFERENCE = "R28_E0"
FIVE = {f: f"R28_{f}_FIVE_ADD" for f in ("F1", "F2", "F3")}
COUNTERFACTUAL = {f: f"{f}_FIVE_E0_BUDGET_REPLAY" for f in ("F1", "F2")}
SLOT = ["execution_date", "sleeve_id", "selection_rank"]
BRIDGE_DATES = ("2026-06-02", "2026-07-01")
FLAGS = {"CURRENT_BASELINE_CHANGED": False, "PRODUCTION_CONFIG_CHANGED": False, "AUTO_PROMOTE": False}
