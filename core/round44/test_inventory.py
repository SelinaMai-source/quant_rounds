"""Inventory checks use generated data and in-memory tables, never market services."""

import pytest

from core.round44 import inventory as i


def test_minute_clock_duplicate_slot_after_close_and_holdout():
    with i.connect() as db:
        db.execute("""CREATE TEMP TABLE sample AS WITH grid AS (
            SELECT unnest AS instrument_id,n,IF(unnest='later',date '2024-01-03',date '2020-03-04') AS trade_date
            FROM range(240) t(n),unnest(['valid','duplicate','late','later','bad_value'])),
            ts AS (SELECT *, (trade_date + time '01:30:00') + interval 1 minute *
               CASE WHEN instrument_id='duplicate' AND n=9 THEN 8 WHEN n>=120 THEN n+90 ELSE n END AS bar_time,
              trade_date+time '07:00:00'+IF(instrument_id='late' AND n=239,interval 1 second,interval 0 second)
              AS event_available_at FROM grid)
            SELECT *, 1 AS open, 1 AS high, 1 AS low, 1 AS close,1 AS volume,
            IF(instrument_id='bad_value' AND n=77,-1,1) AS amount FROM ts""")
        i.aggregate_bars(db, "sample")
        rows = db.execute("SELECT instrument_id,grid,usable FROM bars ORDER BY 1").fetchall()
        assert rows == [
            ("bad_value", True, False),
            ("duplicate", False, False),
            ("late", False, False),
            ("valid", True, True),
        ]


def money(db):
    cols = ", ".join(
        "1.0 AS " + f for f in i.DAILY["daily_money_flow"] if f != "turnover_value"
    )
    db.execute(f"""CREATE TEMP TABLE facts AS SELECT DATE '2023-08-09' AS trade_date,*,{cols}
        FROM (VALUES ('a',DATE '2023-08-09',TIMESTAMP '2023-08-09 15:59:59',1.0),
               ('b',DATE '2023-08-09',TIMESTAMP '2023-08-09 16:00:00',1.0),
               ('c',DATE '2023-08-10',TIMESTAMP '2023-08-09 06:45:00',1.0),
               ('d',DATE '2023-08-09',TIMESTAMP '2023-08-09 06:45:00',0.0),
               ('e',DATE '2023-08-10',TIMESTAMP '2023-08-10 01:25:00',1.0))
        t(instrument_id,available_at,source_updated_at,turnover_value)""")
    db.execute(
        "CREATE TEMP TABLE keys AS SELECT trade_date d,trade_date+1 nxt,instrument_id FROM facts"
    )


def test_eod_clock_utc_offset_boundaries_and_finite_denominator():
    with i.connect() as db:
        money(db)
        report = i.audit_day(db, "daily_money_flow", "facts")
        assert report["total"]["by_close"] == 1
        assert report["total"]["by_eod"] == 2
        assert report["total"]["by_next_0925"] == 4
        assert all(report["total"][k] == 1 for k in i.FLOW)
        assert report["total"]["date_rule_mismatches"] == 2


def test_daily_key_duplicates_do_not_inflate_coverage():
    with i.connect() as db:
        money(db)
        db.execute("INSERT INTO facts SELECT * FROM facts limit 1")
        with pytest.raises(ValueError, match="Duplicate"):
            i.audit_day(db, "daily_money_flow", "facts")


def test_partition_input_cannot_expand_to_wildcard_on_absence():
    with pytest.raises(FileNotFoundError):
        i.files([])


def test_historical_samples_only_report_allowlisted_fields():
    frame = i.pd.DataFrame(
        {
            "TRADE_DATE": ["2023-10-24"],
            "TRADER_NAME": ["example"],
            "BUY_AMOUNT": [76543],
            "unexpected": ["sensitive"],
        }
    )
    clean = i.sanitize_sample({"example": frame}, 20231024)
    assert clean["rows"] == 1 and clean["timestamp_like_fields"] == 0
    assert clean["fields"] == ["BUY_AMOUNT", "TRADER_NAME", "TRADE_DATE"]
    assert all(x not in str(clean) for x in ("example", "76543", "sensitive", "unexpected"))
    assert i.sanitize_sample(frame, 20231023) == {"status": "REJECTED_DATE"}
    assert i.sanitize_sample(frame.drop(columns="TRADE_DATE"), 20231024) == {
        "status": "MISSING_DATE"
    }
    assert i.sanitize_sample(frame.head(0), 20231024) == {"status": "EMPTY"}


def test_worker_only_uses_bounded_date_pair_and_redacts_third_party_errors(monkeypatch):
    from types import SimpleNamespace

    requests = []

    def api(symbols, **kwargs):
        requests.append((symbols, kwargs))
        raise RuntimeError("untrusted details")

    service = SimpleNamespace(get_long_hu_bang=api, get_margin_detail=api)
    sdk = SimpleNamespace(login=lambda **k: True, InfoData=lambda: service)
    fixture = SimpleNamespace(
        dotenv_values=lambda *a, **k: {
            "AMAZINGDATA_" + name: "1" for name in ("USERNAME", "PASSWORD", "HOST", "PORT")
        }
    )
    records = []
    monkeypatch.setitem(i.sys.modules, "AmazingData", sdk)
    monkeypatch.setitem(i.sys.modules, "dotenv", fixture)
    monkeypatch.setattr(i.os, "umask", lambda val: None)
    monkeypatch.setattr(i.os, "write", lambda fd, payload: records.append(payload))
    i.worker(100)
    assert len(requests) == 6
    for symbols, kwargs in requests:
        assert len(symbols) == 3
        assert set(kwargs) == {"begin_date", "end_date"}
        assert 20180102 <= kwargs["begin_date"] == kwargs["end_date"] <= 20231229
    assert b"untrusted" not in records[0]
    assert {x["status"] for x in i.json.loads(records[0])["samples"]} == {"SDK_ERROR"}
