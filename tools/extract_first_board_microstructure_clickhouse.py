#!/usr/bin/env python3
"""Read the bounded Hermes microstructure supplement from ClickHouse.

The script intentionally uses only the Python standard library so it can run
on the database-allowlisted relay host. Credentials are read from environment
variables and are never written to output or error messages.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import urllib.error
import urllib.request
from pathlib import Path


STOCK_QUERY = r"""
WITH close_limit AS (
    SELECT DISTINCT i.TRADE_DATE AS trade_date, i.TICKER_SYMBOL AS ticker_symbol
    FROM hermes.mkt_limit_ind i
    INNER JOIN hermes.mkt_equd d
      ON i.TRADE_DATE=d.TRADE_DATE AND i.TICKER_SYMBOL=d.TICKER_SYMBOL
    INNER JOIN hermes.mkt_limit l
      ON i.TRADE_DATE=l.TRADE_DATE AND i.TICKER_SYMBOL=l.TICKER_SYMBOL
    WHERE i.TRADE_DATE BETWEEN '{start}' AND '{end}'
      AND i.LIMIT_TYPE='01'
      AND d.TURNOVER_VOL > 0
      AND d.CLOSE_PRICE >= l.LIMIT_UP_PRICE - 0.0001
)
SELECT
    c.trade_date,
    c.ticker_symbol,
    argMax(t1.OCVP, t1.UPDATE_TIME) AS OCVP,
    argMax(t1.PCV, t1.UPDATE_TIME) AS PCV,
    argMax(t1.NCV, t1.UPDATE_TIME) AS NCV,
    argMax(t1.BCVP_15MIN, t1.UPDATE_TIME) AS BCVP_15MIN,
    argMax(t4.SMART_MONEY, t4.UPDATE_TIME) AS SMART_MONEY,
    argMax(t4.VOI, t4.UPDATE_TIME) AS VOI,
    argMax(t4.INF_BUY_RATIO_CLOSE, t4.UPDATE_TIME) AS INF_BUY_RATIO_CLOSE,
    argMax(l.UP_LIMIT_REACHED_TIMES, l.UPDATE_TIME) AS UP_LIMIT_REACHED_TIMES,
    greatest(max(t1.UPDATE_TIME), max(t4.UPDATE_TIME), max(l.UPDATE_TIME)) AS source_updated_at
FROM close_limit c
LEFT JOIN hermes.equ_h2l_factor_t1 t1
  ON c.trade_date=t1.TRADE_DATE AND c.ticker_symbol=t1.TICKER_SYMBOL
LEFT JOIN hermes.equ_h2l_factor_t4 t4
  ON c.trade_date=t4.TRADE_DATE AND c.ticker_symbol=t4.TICKER_SYMBOL
LEFT JOIN hermes.mkt_limit l
  ON c.trade_date=l.TRADE_DATE AND c.ticker_symbol=l.TICKER_SYMBOL
GROUP BY c.trade_date, c.ticker_symbol
ORDER BY c.trade_date, c.ticker_symbol
"""

MARKET_QUERY = r"""
SELECT
    TRADE_DATE AS trade_date,
    argMax(UP_NUM, UPDATE_TIME) AS UP_NUM,
    argMax(PRE_UP_NUM, UPDATE_TIME) AS PRE_UP_NUM,
    argMax(SUC_RATIO, UPDATE_TIME) AS SUC_RATIO,
    argMax(CON_RATIO, UPDATE_TIME) AS CON_RATIO,
    argMax(FAIL_RATIO, UPDATE_TIME) AS FAIL_RATIO,
    argMax(UPLIMIT_CHG, UPDATE_TIME) AS UPLIMIT_CHG,
    max(UPDATE_TIME) AS source_updated_at
FROM hermes.mkt_limit_stats
WHERE TRADE_DATE BETWEEN '{start}' AND '{end}'
GROUP BY TRADE_DATE
ORDER BY TRADE_DATE
"""


def _query(url: str, user: str, password: str, sql: str, destination: Path) -> None:
    request = urllib.request.Request(
        url,
        data=(sql + " FORMAT TabSeparatedWithNames").encode("utf-8"),
        method="POST",
    )
    token = base64.b64encode(f"{user}:{password}".encode()).decode()
    request.add_header("Authorization", f"Basic {token}")
    temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    try:
        with urllib.request.urlopen(request, timeout=600) as response, temporary.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        os.replace(temporary, destination)
    except urllib.error.HTTPError as error:
        temporary.unlink(missing_ok=True)
        detail = error.read(1000).decode("utf-8", errors="replace")
        detail = detail.replace(password, "***REDACTED***").replace(url, "***ENDPOINT***")
        raise RuntimeError(f"ClickHouse query failed: {detail}") from None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", default="2022-01-01")
    parser.add_argument("--end", default="2026-07-24")
    args = parser.parse_args()
    url = os.getenv("HERMES_CLICKHOUSE_URL")
    user = os.getenv("HERMES_CLICKHOUSE_USER")
    password = os.getenv("HERMES_CLICKHOUSE_PASSWORD")
    if not all((url, user, password)):
        raise RuntimeError("missing HERMES_CLICKHOUSE_URL/USER/PASSWORD")
    args.out.mkdir(parents=True, exist_ok=False)
    stock = args.out / "stock_microstructure.tsv"
    market = args.out / "market_limit_stats.tsv"
    _query(url, user, password, STOCK_QUERY.format(start=args.start, end=args.end), stock)
    _query(url, user, password, MARKET_QUERY.format(start=args.start, end=args.end), market)
    manifest = {
        "status": "extracted",
        "start": args.start,
        "end": args.end,
        "source": "Hermes ClickHouse",
        "credential_fields_persisted": [],
        "files": {
            stock.name: {"sha256": _sha256(stock), "bytes": stock.stat().st_size},
            market.name: {"sha256": _sha256(market), "bytes": market.stat().st_size},
        },
    }
    (args.out / "extraction_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
