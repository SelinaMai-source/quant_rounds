"""Read-only source discovery and acquisition. Credentials stay in the existing session."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from time import sleep

from core.round27.hermes import _module

CATALOG = """SELECT name,engine,comment FROM system.tables WHERE database='hermes'
 AND match(lower(name),'bond|(^|_)cb_|(^|_)cb$|conv|unlock|float|restrict|issue|redeem|coupon|share') ORDER BY name"""
COLUMNS = """SELECT table,name,type,comment FROM system.columns WHERE database='hermes'
 AND (table IN ('equ_float_sub','equ_float_excit_sub','md_security') OR
 match(lower(table),'bond|(^|_)cb_|(^|_)cb$|conv|unlock|restrict|redeem|coupon')) ORDER BY table,position"""


def auth():
    settings = {}
    config = Path.home()/".config/hermes.env"
    if config.is_file():
        for raw in config.read_text().splitlines():
            key, sep, value = raw.strip().removeprefix("export ").partition("=")
            if sep:
                settings[key] = value.strip().strip("\"'")
    values = [os.getenv(key,settings.get(key)) for key in
              ("HERMES_CLICKHOUSE_URL","HERMES_CLICKHOUSE_USER","HERMES_CLICKHOUSE_PASSWORD")]
    if not all(values):
        raise RuntimeError("Existing Hermes HTTP profile is unavailable")
    return values


def fetch(root, name, query):
    path = root/"cache"/f"{name}.tsv"
    if path.is_file():
        return path
    query_tool = _module("extract_first_board_microstructure_clickhouse")._query
    for attempt in range(2):
        try:
            query_tool(*auth(), query, path)
            return path
        except Exception:
            if not attempt:
                sleep(2)
    raise RuntimeError(f"Hermes read-only query failed twice: {name}")


def probe(root):
    import importlib.util
    import zyquant
    from core.round27.io import write_json
    queries = {"table_catalog":CATALOG,"column_catalog":COLUMNS}
    with ThreadPoolExecutor(2) as pool:
        result = [pool.submit(fetch,root,k,q) for k,q in queries.items()]
        for future in result:
            future.result()
    tushare_sdk = importlib.util.find_spec("tushare") is not None
    tushare_env = any(os.getenv(k) for k in ("TUSHARE_TOKEN","TUSHARE_API_TOKEN","TS_TOKEN"))
    tushare_config = any(p.is_file() for p in (Path.home()/".tushare/token.csv",Path.home()/".tushare/token",
                                             Path.home()/"tk.csv",Path.home()/".config/tushare.env"))
    write_json(root/"audit/access_probe.json",{"zyquant":zyquant.__version__, "hermes_read_only_http":"system tables and columns queried",
               "tushare_sdk_present":tushare_sdk,"tushare_config_present":tushare_env or tushare_config})

EVENT_TABLES = ("equ_float_sub","equ_float_excit_sub","equ_shares_float","equ_ipo_share_float","equ_reform_share_float")


def unlock_download(root):
    with ThreadPoolExecutor(5) as pool:
        tasks = [pool.submit(fetch,root,table,f"SELECT * FROM hermes.{table}") for table in EVENT_TABLES]
        for task in tasks:
            task.result()


def extended_probe(root):
    queries = {
        "extended_catalog":"""SELECT name,engine,comment FROM system.tables WHERE database='hermes'
            AND NOT endsWith(name,'_local') AND match(lower(name),'bnd|bds|debt|fixed|ann|notice|pub|issue|mkt_d|mktd|sec') ORDER BY name""",
        "unlock_ddl":"""SELECT name,create_table_query FROM system.tables WHERE database='hermes'
            AND name IN ('equ_float_sub_local','equ_float_excit_sub_local','equ_shares_float_local','equ_ipo_share_float_local')""",
        "security_classes":"""SELECT ASSET_CLASS,count(),min(LIST_DATE),max(DELIST_DATE)
             FROM hermes.md_security WHERE EXCHANGE_CD IN ('XSHE','XSHG','XBEI') GROUP BY ASSET_CLASS""",
    }
    for key,q in queries.items():
        fetch(root,key,q)


def amazing_probe(root, project):
    """Try existing SDK rights for historically inactive CBs and notice metadata."""
    import AmazingData as sdk
    import pandas as pd
    from core.round27.amazing import login_kwargs,sdk_output_suppressed,query_kline_safe
    from core.round27.io import write_json,write_parquet
    from core.stock_readonly import sha256_file

    marker = root/"audit/amazing_probe.json"
    if marker.is_file():
        return
    evidence = {}
    with sdk_output_suppressed():
        try:
            valid = sdk.login(**login_kwargs())
        except Exception as exc:
            valid = False
            evidence["login_error"] = type(exc).__name__
        evidence["login"] = bool(valid)
        if valid:
            base = sdk.BaseData()
            stock = ["000001.SZ","300750.SZ","600519.SH","688981.SH"]
            bonds = ["110031.SH","123003.SZ","113050.SH","127005.SZ","113053.SH","118000.SH"]
            history = pd.read_csv(project/"result/round31_r7_v1/cache/issuer_listing.tsv",sep="\t",
                                  usecols=["TICKER_SYMBOL","ASSET_CLASS","EXCHANGE_CD","DELIST_DATE"],dtype=str)
            candidates = history.loc[history.ASSET_CLASS.eq("B") & history.TICKER_SYMBOL.str.match(
                                r"^(11[0138]|12[3578])[0-9]{3}$",na=False)]
            codes = (candidates.TICKER_SYMBOL+"."+candidates.EXCHANGE_CD.map({"XSHG":"SH","XSHE":"SZ"})).dropna()
            evidence["hermes_cb_prefix_codes"] = int(codes.nunique())
            evidence["hermes_cb_prefix_codes_delisted"] = int(candidates.DELIST_DATE.ne("\\N").sum())
            info = sdk.InfoData()
            service = sdk.MarketData(base.get_calendar())
            for method,ids in {"get_kzz_corr":bonds,"get_kzz_issuance":bonds,"get_kzz_suspend":bonds,
                               "get_kzz_call":bonds,"get_kzz_put_call_item":bonds,"get_equity_restricted":stock,
                               "get_dividend":stock}.items():
                try:
                    result = getattr(info,method)(ids,local_path=str(root/"cache"),is_local=False)
                    if isinstance(result,dict):
                        result = pd.concat({k:x for k,x in result.items() if isinstance(x,pd.DataFrame)},names=["sdk_code"]).reset_index()
                    if not isinstance(result,pd.DataFrame):
                        evidence[method] = {"type":type(result).__name__}
                        continue
                    path = root/"cache"/f"amazing_{method}.parquet"
                    write_parquet(path,result)
                    evidence[method] = {"rows":len(result),"fields":list(result.columns),"sha256":sha256_file(path)}
                except Exception as exc:
                    evidence[method] = {"error":type(exc).__name__}
            try:
                quotes,audit = query_kline_safe(service,bonds,begin=20150101,end=20261130,period=sdk.constant.Period.day.value)
                path = root/"cache"/"amazing_cb_quote_probe.parquet"
                write_parquet(path,quotes)
                evidence["historical_quotes"] = {"rows":len(quotes),"fields":list(quotes.columns),"sha256":sha256_file(path),
                                                  "ok":bool(audit.get("ok",False))}
            except Exception as exc:
                evidence["historical_quotes"] = {"error":type(exc).__name__}
    write_json(marker,evidence)


BOND_LISTING = """SELECT SECURITY_ID,PARTY_ID,TICKER_SYMBOL,EXCHANGE_CD,SEC_SHORT_NAME,SEC_FULL_NAME,LIST_DATE,DELIST_DATE,
 UPDATE_TIME,_is_deleted,_version FROM hermes.md_security WHERE ASSET_CLASS='B' AND EXCHANGE_CD IN ('XSHG','XSHE')
 AND match(TICKER_SYMBOL,'^(11[0138]|12[3578])[0-9]{3}$')"""


def bond_listing(root):
    import pandas as pd

    raw = pd.read_csv(fetch(root,"hermes_bond_listing",BOND_LISTING),sep="\t",dtype={"TICKER_SYMBOL":str},na_values=r"\N")
    x = raw.sort_values("_version").drop_duplicates("SECURITY_ID",keep="last")
    x = x.loc[x._is_deleted.eq(0)&x.SEC_FULL_NAME.str.contains(r"可转换|可转债",na=False)&
              ~x.SEC_FULL_NAME.str.contains(r"可交换|分离|私募|非公开",na=False)&
              x.LIST_DATE.le("2026-11-30")&x.DELIST_DATE.fillna("2099").ge("2014-01-01")].copy()
    x["code"] = x.TICKER_SYMBOL+"."+x.EXCHANGE_CD.map({"XSHG":"SH","XSHE":"SZ"})
    return x


def download_bonds(root):
    import AmazingData as sdk
    import pandas as pd
    from core.round27.amazing import login_kwargs,sdk_output_suppressed,query_kline_safe
    from core.round27.io import write_json,write_parquet
    from core.stock_readonly import sha256_file

    place = root/"cache/bonds"
    place.mkdir(parents=True,exist_ok=True)
    x = bond_listing(root)
    codes = sorted(x.code.unique())
    rows = []
    with sdk_output_suppressed():
        if not sdk.login(**login_kwargs()):
            raise RuntimeError("AmazingData authorization failed")
        base = sdk.BaseData()
        info = sdk.InfoData()
        market = sdk.MarketData(base.get_calendar())
    for offset in range(0,len(codes),32):
        batch = codes[offset:offset+32]
        for kind in ("issuance","suspend","quotes"):
            file = place/f"{kind}_{offset:04d}.parquet"
            result = None
            if not file.is_file():
                for _ in range(2):
                    try:
                        with sdk_output_suppressed():
                            if kind=="quotes":
                                result,proof = query_kline_safe(market,batch,begin=20140101,end=20261130,period=sdk.constant.Period.day.value)
                                if not proof.get("ok"):
                                    result = None
                            else:
                                result = getattr(info,f"get_kzz_{kind}")(batch,local_path=str(place),is_local=False)
                    except Exception:
                        result = None
                    if isinstance(result,pd.DataFrame):
                        break
                if isinstance(result,pd.DataFrame):
                    write_parquet(file,result)
            rows.append({"source":kind,"first":batch[0],"last":batch[-1],"codes":len(batch),
                        "file":str(file.relative_to(root)),"sha256":sha256_file(file) if file.is_file() else None})
        print(f"Bond data {min(offset+32,len(codes))}/{len(codes)}",flush=True)
    write_json(root/"audit/bond_download.json",rows)
