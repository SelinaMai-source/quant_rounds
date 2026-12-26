"""Verify the alternative-data projection and paired descriptive statistics."""

import pandas as pd
import numpy as np
import pytest
from study51 import ALT, FIRST, YEARS
from bridge51 import align
from attribution51 import effect


def test_coverage_keeps_zero_and_absence_distinct():
    e = pd.DataFrame(dict(trade_date=FIRST, instrument_id=["a", "b", "c"]))
    z = e.iloc[:2].assign(
        **{ALT[0]: [0.0, 0.1], ALT[3]: [np.nan, np.nan], "other": 1234}
    )
    x, names = align(e, z, {ALT[0]: False})
    assert names == [ALT[0]]
    assert "other" not in x and x[ALT[0]][0] == 0 and pd.isna(x[ALT[0]][2])
    with pytest.raises(ValueError, match="decision"):
        align(e, z, {})
    with pytest.raises(ValueError, match="identity"):
        align(e, pd.concat([z, z]), {ALT[0]: False})


def test_paired_effects_do_not_compare_different_tie_paths():
    p = pd.DataFrame(
        [
            dict(
                batch=0,
                tie=i,
                scenario="original",
                annual=0.1 * i,
                sharpe=0.2,
                dd=-0.12,
                ex3=0.1,
                **{str(y): 0.03 for y in YEARS},
            )
            for i in [1, 2]
        ]
    )
    c = p.copy()
    c.loc[0, ["annual", "sharpe", "ex3", "2022"]] += 0.02
    a = effect(c.iloc[::-1], p)
    assert (a["joint_paths"], a["positive_years"]) == (1, 1)
    with pytest.raises(ValueError, match="unpaired"):
        effect(c, p.iloc[1:])
