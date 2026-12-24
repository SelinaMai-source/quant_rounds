"""Read the earlier fixed comparison for the same development sessions only."""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from core.round44.stats import _slice
from .contract import START, END, YEARS, OUT, check, dev
from .extract import read


def prior(folder):
    hist = []
    for stage in ["stage1", *[f"reset_{y}" for y in YEARS]]:
        annual = stage != "stage1"
        y = int(stage[-4:]) if annual else 2018
        z = y if annual else 2023
        path = folder / stage / "S0"
        for name in ["R7_REF", "F11_rawF_open"]:
            data = read(
                path / (name + ".parquet"),
                "trade_date",
                ["trade_date", "total_asset", "daily_return", "trades", "wins"],
                max(START, pd.Timestamp(y, 1, 1)),
                min(END, pd.Timestamp(z, 12, 31)),
            )
            check(
                data.total_asset.iloc[0] == 300000 and data.trade_date.max() <= END,
                "prior stage",
            )
            if name == "R7_REF" and not annual:
                pd.testing.assert_frame_equal(
                    dev("reference_nav"),
                    data[["trade_date", "total_asset"]],
                    check_dtype=False,
                    check_exact=True,
                )
            np.testing.assert_array_equal(
                data.daily_return,
                data.total_asset / data.total_asset.shift(fill_value=300000) - 1,
            )
            met, _ = _slice(data, y, z)
            hist.append(dict(code=name, period=str(y) if annual else "dev", **met))
    df = pd.DataFrame(hist)
    df.to_csv(OUT / "prior_dev.csv", index=False)
    print(df[df.period.eq("dev")].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prior-daily-dir", type=Path, required=True)
    prior(p.parse_args().prior_daily_dir)
