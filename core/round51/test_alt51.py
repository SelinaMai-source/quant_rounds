"""Synthetic tests for historic visibility, duplicate disclosures and amount reconciliation."""

import io
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

if __package__:
    from .alt51 import (
        END,
        FIRST,
        KEYS,
        LH,
        REFERENCE,
        billboard,
        daily_reasons,
        derive_margin,
        eligible_clock,
        exchange_rows,
        fetch_page,
        panel_keys,
        shift_to_event,
        top5_ratios,
    )
else:
    from alt51 import (
        END,
        FIRST,
        KEYS,
        LH,
        REFERENCE,
        billboard,
        daily_reasons,
        derive_margin,
        eligible_clock,
        exchange_rows,
        fetch_page,
        panel_keys,
        shift_to_event,
        top5_ratios,
    )


def test_no_multi_session_reason():
    reasons = [
        "日换手率达到20%的前五只证券",
        "连续三个交易日内日涨幅累计达到20%",
        "异常期间日价格涨幅",
        "日均融资买入",
        "日收盘价格涨幅",
    ]
    assert daily_reasons(pd.DataFrame({"EXPLANATION": reasons})).tolist() == [
        True,
        False,
        False,
        False,
        True,
    ]


def disclosures():
    d = pd.Timestamp("2020-02-03")
    rows = pd.DataFrame(
        {"trade_date": [d], "instrument_id": ["000001.XSHE"], "amount": [100.0]}
    )
    event = {"TRADE_DATE": str(d), "SECUCODE": "000001.SZ"}
    net = pd.DataFrame(
        [
            {
                **event,
                "TRADE_ID": i,
                "EXPLANATION": reason,
                "BILLBOARD_NET_AMT": 10.0,
                "BILLBOARD_BUY_AMT": 20.0,
                "BILLBOARD_SELL_AMT": 10.0,
                "ACCUM_AMOUNT": 100.0,
            }
            for i, reason in enumerate(("日换手率", "日涨幅", "异常期间日价格涨幅"))
        ]
    )
    inst = (
        net[["TRADE_DATE", "SECUCODE", "EXPLANATION"]]
        .iloc[:0]
        .assign(NET_BUY_AMT=np.nan, BUY_AMT=np.nan, SELL_AMT=np.nan)
    )
    seats = pd.DataFrame(
        [
            {
                **event,
                "TRADE_ID": i,
                "OPERATEDEPT_NAME": "拉萨测试" if j == 0 else str(j),
                "BUY": float(6 - j),
                "SELL": 2.0,
                "NET": float(4 - j),
            }
            for i in range(3)
            for j in range(5)
        ]
    )
    return rows, net, inst, seats


def test_repeated_reasons_and_mirrored_seat_not_summed():
    rows, net, inst, seats = disclosures()
    values, stats = billboard(rows, net, inst, seats, seats)
    assert len(values) == 1 and stats["repeated_reasons"] == 1
    np.testing.assert_allclose(
        values[LH + [REFERENCE]].to_numpy(), [[0.1, 0, 0.3, 0.04]]
    )


def test_unreported_or_conflicting_is_not_zero():
    rows, net, inst, seats = disclosures()
    net.loc[0, ["BILLBOARD_NET_AMT", "BILLBOARD_BUY_AMT"]] = [11.0, 21.0]
    partial = seats.groupby("TRADE_ID").head(4)
    values, stats = billboard(rows, net, inst, partial, seats)
    assert values[LH + [REFERENCE]].isna().all().all()
    assert stats["conflicts"][LH[0]] == 1


def test_buy_denominator_is_five_disclosed_buy_amounts():
    _, _, _, seats = disclosures()
    seats.loc[seats.TRADE_ID == 1, "BUY"] = 0
    ratio = top5_ratios(seats)
    assert ratio[0] == pytest.approx(0.3) and np.isnan(ratio[1])


def test_recorded_repayment_vs_balance_adjustments():
    v = pd.DataFrame(
        {
            "instrument_id": ["a.XSHG", "b.XSHE", "c.XSHE", "d.XSHE", "e.XSHE"],
            "buy": 20.0,
            "repay": [7.0, np.nan, np.nan, np.nan, np.nan],
            "financing_buy_value": 20.0,
            "financing_repayment_value": [7.0, 7.0, 6.0, np.nan, 7.0],
            "balance": 113.0,
            "prior_balance": [99.0, 100.0, 100.0, 100.0, 100.0],
            "five_back": [0.0, 100.0, 100.0, 100.0, 100.0],
            "local_five_back": 100.0,
            "financing_balance": [113.0, 113.0, 113.0, 113.0, 112.0],
            "amount": 200.0,
        }
    )
    x = derive_margin(v)
    assert x.margin_net_buy_ratio.isna().all()
    np.testing.assert_allclose(
        x.sz_checked_net_diagnostic, [np.nan, 0.065, np.nan, np.nan, np.nan]
    )
    v.loc[0, "prior_balance"] = 100
    assert derive_margin(v).margin_net_buy_ratio.iloc[0] == pytest.approx(0.065)
    v.loc[0, "repay"] = np.nan
    assert np.isnan(derive_margin(v).margin_net_buy_ratio.iloc[0])
    assert np.isnan(x.margin_bal_chg_5d.iloc[0]) and x.margin_bal_chg_5d.iloc[
        1
    ] == pytest.approx(0.13)


def test_daily_clock_local_timezone_and_strict_0915():
    t = pd.DataFrame(
        {
            "source_updated_at": [
                "2020-01-06T01:14:59Z",
                "2020-01-06T01:15:00Z",
                "2020-01-06T01:10:00Z",
            ],
            "available_at": ["2020-01-06", "2020-01-06", "2020-01-07"],
            "next_session": pd.Timestamp("2020-01-06"),
        }
    )
    assert eligible_clock(t).tolist() == [True, False, False]


def test_lag_uses_sessions_not_observed_margin_rows():
    days = pd.bdate_range("2020-01-01", periods=7)
    z = pd.DataFrame(
        {"trade_date": days[[0, 2]], "instrument_id": "a", "balance": [1, 2]}
    )
    v = shift_to_event(z, days, 5, "balance", "base")
    assert len(v) == 1 and v.trade_date.iloc[0] == days[5] and v.base.iloc[0] == 1


def test_exchange_layout_rejects_wrong_day_or_count():
    statement = {
        "result": [
            {
                "stockCode": "600000",
                "opDate": "20150105",
                "rzye": 10,
                "rzmre": 3,
                "rzche": 1,
            }
        ],
        "pageHelp": {"total": 1},
    }
    day = pd.Timestamp("2015-01-05")
    assert exchange_rows(json.dumps(statement), "XSHG", day)[0] == (
        "600000.XSHG",
        10,
        3,
        1,
    )
    with pytest.raises(ValueError):
        exchange_rows(json.dumps(statement), "XSHG", END)
    statement["pageHelp"]["total"] = 2
    with pytest.raises(ValueError):
        exchange_rows(json.dumps(statement), "XSHG", day)


def test_shenzhen_has_no_repayment_field():
    def row(a, b, c, d):
        return (
            "<row>"
            + "".join(
                f'<c r="{k}2"><is><t>{v}</t></is></c>'
                for k, v in zip("ABCD", (a, b, c, d))
            )
            + "</row>"
        )

    blob = io.BytesIO()
    with ZipFile(blob, "w") as book:
        book.writestr(
            "xl/worksheets/sheet1.xml",
            row("证券代码", "证券简称", "融资买入额(元)", "融资余额(元)")
            + row("000001", "A", "55", "1,000"),
        )
    record = exchange_rows(blob.getvalue(), "XSHE", FIRST)[0]
    assert record[:3] == ("000001.XSHE", 1000.0, 55.0) and np.isnan(record[3])


def test_cache_and_parquet_reject_unbounded_queries(tmp_path):
    with pytest.raises(ValueError):
        fetch_page(None, "net", 2024, 1, tmp_path)
    bad = tmp_path / "bad.parquet"
    pd.DataFrame({KEYS[0]: [pd.Timestamp("2024-01-02")], KEYS[1]: ["abc"]}).to_parquet(
        bad, index=False
    )
    with pytest.raises(ValueError, match="cutoff"):
        panel_keys(bad)
