import numpy as np
import pandas as pd
import pytest
from styles import indicators, holm


def test_future_observations_do_not_change_history():
    fields = [
        "market_up_ratio",
        "size_spread",
        "cross_vol",
        "ew_return",
        "market_seal_success_rate",
        "market_limit_count",
        "prev_limit_relimit_rate",
    ]
    x = pd.DataFrame(
        np.random.default_rng(34).random((252, 7)),
        columns=fields,
        index=pd.bdate_range("2020-01-01", periods=252),
    )
    a = indicators(x)
    x.iloc[150:] = 0
    pd.testing.assert_frame_equal(a.iloc[:150], indicators(x).iloc[:150])
    assert a.shape == (252, 14)
    with pytest.raises(ValueError):
        indicators(x[::-1])
    np.testing.assert_allclose(holm([0.001, 0.2, 0.01]), [0.003, 0.2, 0.02])
