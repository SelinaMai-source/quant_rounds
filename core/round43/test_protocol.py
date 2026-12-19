"""Tests for the timing boundary, market data linkage, and admission ledger."""

import csv
import io

import numpy as np
import pandas as pd
import pytest

from . import opening, sleeves
from . import registry as reg
from .timestamps import TIME, marks, summary


def test_pre_registration_is_complete():
    rows = list(csv.DictReader(io.StringIO(reg.trials())))
    assert [r["code"] for r in rows if r["counted"] == "1"] == reg.CODES
    assert len(reg.CODES) == 9
    assert reg.digest(reg.REGISTER) == reg.read(reg.SPEC)["registry_sha256"]
    assert reg.REGISTER.read_text() == reg.trials()
    assert reg.read(reg.SPEC)["fees"] == "ROUND7_FLAT_5BP"
    assert not reg.read(reg.SPEC)["AUTO_PROMOTE"]
    assert not reg.read(reg.SPEC)["PRODUCTION_CONFIG_CHANGED"]


def test_independent_gate_and_no_fictitious_cuts():
    assert sleeves.passes(0.80, 1.0)
    assert not sleeves.passes(0.80, 0.0)
    assert not sleeves.passes(0.799, 20.0)
    assert not sleeves.passes(np.nan, 20.0)
    assert not opening.passes(5, pd.Series(dtype=float))
    assert not opening.passes(6, pd.Series([-0.1, 0.1]))
    assert not opening.passes(3, pd.Series([-0.1]))
    assert opening.passes(4, pd.Series([-0.1]))


def quotes():
    d = pd.Timestamp("2023-01-03")
    x = pd.DataFrame(
        {
            "trade_time": [
                d + pd.Timedelta("09:20:00"),
                d + TIME,
                d + TIME + pd.Timedelta(seconds=2),
            ],
            "trading_phase_code": ["C", "T", "T"],
            "code": ["600000.SH"] * 3,
            "last": [0.0, 10.0, 10.0],
            "volume": [0.0, 100.0, 100.0],
            "amount": [0.0, 1000.0, 1000.0],
            "num_trades": [0, 1, 1],
            "pre_close": [9.0, 9.0, 9.0],
            "open": [0.0, 10.0, 10.0],
        }
    )
    return x.assign(bid_price1=10.0, ask_price1=10.0, bid_volume1=100.0, ask_volume1=100.0)


def test_clock_is_only_a_lower_bound():
    raw = marks(quotes()).reset_index()
    assert raw.virtual.iat[0] == 10.0
    assert raw.trade_time.iat[0] == raw.next1_date.iat[0] + TIME
    raw = raw.assign(
        on_second=True,
        late=False,
        at_open=raw.trade_time,
        paused=False,
        open_mismatch=False,
        pre_close_mismatch=False,
        pre_match_proven=False,
        complete_inputs=True,
    )
    r = summary(raw)
    assert r["same_second_unproven"] == 1 and r["pre_match"] == 0


def test_ambiguous_open_cannot_be_fixed_by_later_quote():
    x = quotes()
    conflict = x.iloc[[1]].assign(open=11.0, amount=1100.0, last=11.0)
    m = marks(pd.concat([x, conflict], ignore_index=True))
    assert m.trade_time.isna().all() and m.open.isna().all()


def test_stale_virtual_and_bad_amount():
    x = quotes()
    x.loc[0, "trade_time"] -= pd.Timedelta(seconds=31)
    x.loc[1, "amount"] += 2.0
    m = marks(x)
    assert m.virtual.isna().all() and m.trade_time.isna().all()


def test_index_must_match_each_market_session(tmp_path, monkeypatch):
    dates = pd.to_datetime(["2018-01-02", "2018-01-03"])
    monkeypatch.setattr(sleeves, "ARCHIVE", tmp_path)
    monkeypatch.setattr(sleeves, "PRIVATE", tmp_path)
    pd.DataFrame({"trade_date": dates}).to_parquet(tmp_path / "nav.parquet")
    (tmp_path / "index").mkdir()
    path = tmp_path / "index" / "000905.SH_dev.parquet"
    series = pd.DataFrame({"kline_time": dates, "code": "000905.SH", "close": [99.0, 100.0]})
    series.to_parquet(path)
    assert sleeves.closing_prices().tolist() == [99.0, 100.0]
    series.head(1).to_parquet(path)
    with pytest.raises(ValueError, match="calendar"):
        sleeves.closing_prices()
    series.assign(code="000905.SZ").to_parquet(path)
    with pytest.raises(ValueError, match="instrument"):
        sleeves.closing_prices()


def test_older_symbol_is_selected_only_after_its_effective_date(tmp_path, monkeypatch):
    from . import capture

    monkeypatch.setattr(capture, "PRIVATE", tmp_path)
    monkeypatch.setattr(capture, "news", lambda *args: None, raising=False)
    day = pd.Timestamp("2024-02-08")
    frame = pd.DataFrame(
        {"code": ["300002.SZ"], "instrument_id": ["300002.XSHE"], "next1_date": [day]}
    )
    monkeypatch.setattr(capture, "keys", lambda: frame)
    path = tmp_path / "holdout/snapshots"
    path.mkdir(parents=True)
    snapshot = path / f"{day.date()}.parquet"
    pd.DataFrame({"code": ["300003.SZ"], "trade_time": [day + TIME]}).to_parquet(snapshot)
    for table in ("md_security", "md_sec_chg"):
        (tmp_path / table).mkdir()
    pd.DataFrame(
        {"SECURITY_ID": [4], "TICKER_SYMBOL": ["300002"], "EXCHANGE_CD": ["XSHE"]}
    ).to_parquet(tmp_path / "md_security/part-all.parquet")
    pd.DataFrame(
        {
            "SECURITY_ID": [4, 4],
            "SEC_INFO_TYPE": ["0111"] * 2,
            "VALUE": ["300001", "300002"],
            "BEGIN_DATE": ["2013-01-01", "2025-01-02"],
        }
    ).to_parquet(tmp_path / "md_sec_chg/part-all.parquet")

    class FakeMarket:
        def query_snapshot(self, names, **kwargs):
            assert names == ["300001.SZ"] and kwargs["end_date"] == 20240208
            return {
                20240208: {names[0]: pd.DataFrame({"code": names, "trade_time": [day + TIME]})}
            }

    capture.restore_symbols(FakeMarket(), tmp_path)
    assert set(pd.read_parquet(snapshot).code) == {"300002.SZ", "300003.SZ"}
