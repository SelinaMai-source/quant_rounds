"""Within-session concentration of gains and timing of sell pressure. No future session."""

from types import FunctionType
import numpy as np
import pandas as pd
from costs51 import divide
from study51 import V, TOP, FIRST, END, OUT, KEYS, base, check, seal, sha

DIRECTION = {
    "last_minute_discount": -1,
    "afternoon_cost_support": 1,
    "weak_holder_weight": -1,
    "vwap_upside_skew": -1,
    "print_rise_efficiency": 1,
    "active_minute_breadth": 1,
    "early_amplitude_share": 1,
    "opening_supply_cost": 1,
}


def measure(opening, high, low, close, volume, amount, cap):
    px = divide(amount, volume)
    v = volume.sum(1)
    p = divide(amount.sum(1), v)
    dev = px - p[:, None]
    top = close[:, -1]
    m2 = divide(np.nansum(volume * dev**2, axis=1), v)
    m3 = divide(np.nansum(volume * dev**3, axis=1), v)
    steps = np.diff(np.column_stack([opening[:, 0], close]), axis=1)
    movers = (steps > 0).sum(1) + (steps < 0).sum(1)
    x = pd.DataFrame(
        dict(
            last_minute_discount=1
            - divide(divide(amount[:, -3:].sum(1), volume[:, -3:].sum(1)), top),
            afternoon_cost_support=divide(
                divide(amount[:, 120:].sum(1), volume[:, 120:].sum(1)), p
            )
            - 1,
            weak_holder_weight=divide(
                (amount * (px < p[:, None])).sum(1), amount.sum(1)
            ),
            vwap_upside_skew=divide(m3, m2**1.5),
            print_rise_efficiency=divide(top - opening[:, 0], np.abs(steps).sum(1)),
            active_minute_breadth=divide((steps > 0).sum(1), movers),
            early_amplitude_share=divide(
                high[:, :60].max(1) - low[:, :60].min(1), high.max(1) - low.min(1)
            ),
            opening_supply_cost=divide(
                divide(amount[:, :30].sum(1), volume[:, :30].sum(1)), opening[:, 0]
            )
            - 1,
        )
    )
    valid = (
        (volume >= 0).all(1)
        & (amount >= 0).all(1)
        & ((amount > 0) == (volume > 0)).all(1)
    )
    return x.where(pd.Series(valid), axis=0)


def generate(keys, until):
    import simple_micro as m

    scope = dict(vars(m), END=until, compute=measure)
    for k in ("align", "month", "build"):
        scope[k] = FunctionType(getattr(m, k).__code__, scope, k)
    return scope["build"](keys, TOP.parents[1])


if __name__ == "__main__":
    import additive51 as add

    keys = base()[KEYS]
    z = generate(keys, END)
    check(
        z[KEYS].equals(keys) and not np.isinf(z[list(DIRECTION)]).any().any(),
        "finite or missing",
    )
    path = V / "distribution.parquet"
    z.to_parquet(path, index=False)
    seal(
        OUT / "distribution_receipt.json",
        dict(
            fields=list(DIRECTION),
            sha256=sha(path),
            count=z[z.trade_date >= FIRST][list(DIRECTION)].count().to_dict(),
        ),
    )
    add.develop("distribution", {"distribution": DIRECTION}, 30)
