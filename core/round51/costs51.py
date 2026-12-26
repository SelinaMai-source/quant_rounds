"""Pre-entry, session-only measures of cost concentration and transaction urgency."""

import numpy as np
import pandas as pd
from common import TOP, KEYS, check, seal, sha
from study51 import V, OUT, base, FIRST, END

NAMES = {
    "closing_cross_share": "收盘集合竞价成交占比，最后三个分钟桶成交额之和 / 全天成交额",
    "opening_burst": "首个分钟桶成交额 / 早盘首半小时成交额",
    "price_cost_spread": "按分钟成交量加权的分钟均价标准差 / 当日成交均价",
    "minute_amt_conc": "各分钟成交额占全天成交额比重的平方和",
    "limit_absorption": "分钟最低价到涨停且全分钟处于涨停价的成交额 / 全日成交额",
    "peak_flow_discount": "成交额最大一分钟的均价相对当日均价折价",
    "downhill_liquidity": "低于日内累计均价成交的金额占比，累计均价仅取上一分钟及之前",
    "last_cross_pressure": "最后三分钟平均每分钟成交额 / 此前最后半小时平均每分钟成交额",
}


def divide(n, d):
    return np.divide(
        n,
        d,
        out=np.full(np.broadcast_shapes(np.shape(n), np.shape(d)), np.nan),
        where=d > 0,
    )


def cost(opening, high, low, close, volume, amount, cap):
    check(volume.shape == (len(cap), 240), "minute window")
    valid = (
        np.isfinite(amount).all(1)
        & np.isfinite(volume).all(1)
        & (volume >= 0).all(1)
        & (amount >= 0).all(1)
    )
    valid &= ((volume > 0) == (amount > 0)).all(1)
    amt = amount.sum(1)
    shares = volume.sum(1)
    check(not ((amt == 0) & (shares > 0)).any(), "invalid totals")
    avg = divide(amt, shares)
    px = divide(amount, volume)
    second = divide(np.nansum(px * amount, axis=1), shares)
    burst = amount.argmax(1)
    prev_vol = volume.cumsum(1) - volume
    prev_px = divide(amount.cumsum(1) - amount, prev_vol)
    fixed = low >= cap[:, None] - 0.005001
    cross = amount[:, -3:].sum(1)
    res = pd.DataFrame(
        dict(
            closing_cross_share=divide(cross, amt),
            opening_burst=divide(amount[:, 0], amount[:, :30].sum(1)),
            price_cost_spread=divide(np.sqrt(np.maximum(second - avg**2, 0)), avg),
            minute_amt_conc=divide(np.square(amount).sum(1), amt**2),
            limit_absorption=divide((fixed * amount).sum(1), amt),
            peak_flow_discount=1 - divide(px[np.arange(len(cap)), burst], avg),
            downhill_liquidity=divide(
                (((px < prev_px) & (prev_vol > 0)) * amount).sum(1), amt
            ),
            last_cross_pressure=divide(10 * cross, amount[:, 207:237].sum(1)),
        )
    )
    res.loc[~valid] = np.nan
    res.loc[~np.isfinite(cap) | ~np.isfinite(low).all(1), "limit_absorption"] = np.nan
    return res


def make(keys, until):
    import simple_micro as m

    check(keys.trade_date.max() <= until, "closed clock")
    # Isolate the existing minute reader without changing its code or global state in the caller.
    from types import FunctionType

    scope = dict(vars(m), END=until, compute=cost)
    for k in ("align", "month", "build"):
        scope[k] = FunctionType(getattr(m, k).__code__, scope, k)
    return scope["build"](keys, TOP.parents[1])


def run():
    keys = base()[KEYS]
    df = make(keys, END)
    check(
        df[KEYS].equals(keys) and not np.isinf(df[list(NAMES)]).any().any(),
        "projection",
    )
    path = V / "costs.parquet"
    df.to_parquet(path, index=False)
    seal(
        OUT / "costs_receipt.json",
        dict(
            fields=list(NAMES),
            definition=NAMES,
            sha256=sha(path),
            count=df.loc[df.trade_date >= FIRST, list(NAMES)].count().to_dict(),
        ),
    )


if __name__ == "__main__":
    run()
