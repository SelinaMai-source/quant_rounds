"""Recheck real source tables and original formal notices without copying vendor snapshots."""
from datetime import datetime,timezone
from pathlib import Path
import os

import pandas as pd
import requests

from core.round27.hermes import _module
from core.round27.io import write_json
from core.round30_r7_v1.baseline import read,verify_hash
from core.round31_r7_v1.financial import QUERIES
from core.stock_readonly import sha256_file

from .contract import BASE,ROUND32_REFERENCE
from .inputs import verified_archive

OFFICIAL = {
    "600288_2024Q3":"https://static.cninfo.com.cn/finalpage/2024-10-25/1221503766.PDF",
    "002413_2021A":"https://disc.static.szse.cn/download/disc/disk03/finalpage/2022-04-15/d6abe5a4-5700-45f6-bbf1-9f4b6a9ecad5.PDF",
    "unlock_public_notice_20180714":"https://epaper.cs.com.cn/zgzqb/html/2018-07/14/nw.D110000zgzqb_20180714_6-B002.htm",
}
TABLES = ("equ_float_sub","equ_float_excit_sub","equ_shares_float","equ_ipo_share_float",
          "equ_reform_share_float","equ_shares_change","equity_report_predisclo","vw_fdmt_is_new","fdmt_is_n_q_pit")
QUERY = "SELECT table,name,type,comment FROM system.columns WHERE database='hermes' AND table IN ("+(
        ",".join(f"'{x}'" for x in TABLES))+") ORDER BY table,position"


def hermes_schema(root):
    path = root/"cache/hermes_source_schema.tsv"
    if path.is_file():
        return path
    config = Path.home()/".config/hermes.env"
    conf = {}
    if config.is_file():
        for line in config.read_text().splitlines():
            k,sep,val = line.strip().removeprefix("export ").partition("=")
            if sep:
                conf[k] = val.strip().strip("\"'")
    values = [os.getenv(k,conf.get(k)) for k in ("HERMES_CLICKHOUSE_URL","HERMES_CLICKHOUSE_USER","HERMES_CLICKHOUSE_PASSWORD")]
    if not all(values):
        raise RuntimeError("Hermes existing profile unavailable")
    fetch = _module("extract_first_board_microstructure_clickhouse")._query
    for _ in range(2):
        try:
            fetch(*values,QUERY,path)
            return path
        except Exception:
            continue
    raise RuntimeError("Read-only Hermes schema query failed twice")


def sample_originals(root):
    samples = {}
    for name,url in OFFICIAL.items():
        pdf = ".pdf" in url.lower()
        path = root/"cache"/f"{name}{'.pdf' if pdf else '.html'}"
        if not path.exists():
            for _ in range(2):
                try:
                    reply = requests.get(url,timeout=18)
                    reply.raise_for_status()
                    if (pdf and not reply.content.startswith(b"%PDF")) or len(reply.content)<1000:
                        continue
                    path.write_bytes(reply.content)
                    break
                except requests.RequestException:
                    continue
        samples[name] = {"source":url,"local_file":str(path.relative_to(root)),"status":"ACQUIRED" if path.exists() else "UNAVAILABLE"}
        if path.exists():
            samples[name].update({"sha256":sha256_file(path),"bytes":path.stat().st_size})
    write_json(root/"audit/original_documents.json",samples)
    return samples


def financial(project,root):
    archive = read(verified_archive(project,"round31_r7_v1","audit/pit_checks.json",BASE))
    prior = project/"result/round31_r7_v1"
    data,evidence,audit = {},[],{}
    ref_sets = {
        "income_versions":["PARTY_ID","PUBLISH_DATE","ACT_PUBTIME","END_DATE_REP","END_DATE","N_INCOME_ATTR_P","REPORT_TYPE"],
        "pit_single_quarter":["PARTY_ID","PUBLISH_DATE","END_DATE_REP","END_DATE","N_INCOME_ATTR_P"],
        "disclosures":["TICKER_SYMBOL","ACT_DATE","END_DATE","INTL_PUBLISH_DATE"],
        "issuer_listing":["TICKER_SYMBOL","PARTY_ID","EXCHANGE_CD","LIST_DATE","DELIST_DATE"],
    }
    tombstones = []
    dependency_rows = []
    for n,q in QUERIES.items():
        f = prior/"cache"/f"{n}.tsv"
        source = archive["source_files"][n]
        verify_hash(f,source["sha256"])
        raw = pd.read_csv(f,sep="\t",na_values=r"\N",dtype={"TICKER_SYMBOL":str},low_memory=False)
        pk = raw.columns[0]
        dup = raw.loc[raw[pk].duplicated(keep=False)]
        changes = dup.groupby(pk)[[*ref_sets[n],"UPDATE_TIME","_is_deleted"] if "UPDATE_TIME" in raw else
                                  [*ref_sets[n],"_is_deleted"]].nunique(dropna=False).gt(1).sum().astype(int).to_dict()
        latest = raw.sort_values("_version",kind="stable").drop_duplicates(pk,keep="last")
        original = dup.sort_values("_version",kind="stable").drop_duplicates(pk,keep="first")
        removed = latest.loc[latest[pk].isin(original.loc[original._is_deleted.eq(0),pk])&latest._is_deleted.ne(0)]
        if len(removed):
            qfields = ref_sets[n]
            links = removed[[pk,*qfields]].merge(
                latest.loc[latest._is_deleted.eq(0),qfields].drop_duplicates().assign(retained_same_fields=True),
                on=qfields,how="left",validate="many_to_one")
            remains = set(links.loc[links.retained_same_fields.notna(),pk])
            for _,r in removed.iterrows():
                tombstones.append({"source":n,"physical_id":r[pk],"ticker":r.get("TICKER_SYMBOL"),
                                   "party":r.get("PARTY_ID"),"published":r.get("PUBLISH_DATE",r.get("ACT_DATE")),
                                   "report_period":r.get("END_DATE_REP",r.get("END_DATE")),
                                   "vendor_update":r.get("UPDATE_TIME"),"same_selected_fields_retained":r[pk] in remains})
        audit[n] = {"rows":len(raw),"ids_with_multiple_physical_rows":int(dup[pk].nunique()),
                    "observed_field_changes":changes,"active_to_deleted_ids":len(removed)}
        data[n] = latest.loc[latest._is_deleted.eq(0)].copy()
        evidence.append({"source":n,"query":q,"file":str(f.relative_to(project)),"rows":len(raw),"sha256":source["sha256"],
                         "local_delivery_utc":source.get("local_delivery_utc"),"unit":"CNY, date or timestamp in named field",
                         "period":"2011 onward through 2026-11-30; issuer listing historical",
                         "vintage":"latest by ID used in R31; preceding rows only when preserved by vendor"})
    rows = pd.DataFrame(tombstones)
    old_sue = pd.read_parquet(prior/"factors/P1.parquet")
    touched = 0
    if len(rows):
        touched = int(old_sue.source_record_id.isin(rows.loc[rows.source.eq("income_versions"),"physical_id"]).sum())
        symbols = data["issuer_listing"].loc[lambda z:z.ASSET_CLASS.eq("E")].groupby("PARTY_ID").TICKER_SYMBOL.agg(lambda s:tuple(s.unique()))
        for row in rows.itertuples(index=False):
            ticks={row.ticker} if pd.notna(row.ticker) else set(symbols.get(row.party,()))
            date=pd.to_datetime(row.published,errors="coerce")
            # Potential matches by issuer and the dependency envelope of the
            # eight comparative seasonal deltas. This does not assert validity.
            after=old_sue.trade_date.between(date,date+pd.DateOffset(years=4),inclusive="right")
            match=old_sue.loc[after&old_sue.instrument_id.str.split(".").str[0].isin(ticks)]
            dependency_rows.append({"source":row.source,"physical_id":row.physical_id,"issuer_symbols":";".join(sorted(ticks)),
                "potential_candidate_rows_4y":len(match),"potential_nonzero_sue_rows":int(match.nonzero_event.sum()),
                "affected_values_proven":False})
    rows.to_csv(root/"audit/sue_tombstone_ids.csv",index=False)
    pd.DataFrame(dependency_rows).to_csv(root/"audit/sue_tombstone_dependency_screen.csv",index=False)
    # Positive independent samples support specific cells only, not all rolling historical inputs.
    explicit = []
    records = data["income_versions"]
    for code,day,period,profit in [("600288","2024-10-25","2024-09-30",-6413842.21),
                                   ("002413","2022-04-15","2021-12-31",-240755551.15)]:
        hit = records.loc[records.TICKER_SYMBOL.eq(code)&records.PUBLISH_DATE.eq(day)&records.END_DATE.eq(period)&
                          records.END_DATE_REP.eq(period)&records.N_INCOME_ATTR_P.sub(profit).abs().le(.05)]
        explicit.append({"ticker":code,"date":day,"period":period,"published_profit_cny":profit,"matched_source_ids":hit.ID.tolist()})
    write_json(root/"audit/sue_version_audit.json",{"status":"PIT_UNVERIFIED","source_version_counts":audit,
        "known_r31_primary_source_rows_touching_active_to_deleted_ids":touched,
        "dependency_screen":"Potential issuer/date intersections only; physical tombstones do not themselves identify public revisions","original_filing_examples":explicit,
        "affected_rerun":"No outcome-changing first-publication error proved; no speculative correction or account rerun",
        "limitation":"Observed data does not demonstrate full historical version retention; timestamp changes and deletions alone do not establish public revision dates or future leakage.",
        "control_use":"Exclude SUE from trusted EAR conditions"})
    return data,evidence


def unlock(project,root):
    path = verified_archive(project,"round32_r7_v1","audit/unlock_source_versions.csv",ROUND32_REFERENCE)
    old = read(verified_archive(project,"round32_r7_v1","audit/pit_audit.json",ROUND32_REFERENCE))
    float_source = pd.read_csv(path)
    evidence = []
    for row in float_source.itertuples(index=False):
        source = project/"result/round32_r7_v1/cache"/f"{row.source}.tsv"
        verify_hash(source,row.raw_hash)
        evidence.append({"source":row.source,"query":f"SELECT * FROM hermes.{row.source} (prior verified archive)",
            "rows":row.rows,"sha256":row.raw_hash,"file":str(source.relative_to(project)),
            "period":f"{row.publication_start} / {row.publication_end}",
            "unit":"shares in named quantity fields; per-batch reconciliation not qualified",
            "vintage":"mostly newest rows by ID; fail historical original-version gate",
            "local_delivery_utc":datetime.fromtimestamp(source.stat().st_mtime,timezone.utc).isoformat()})
    copy = root/"audit/unlock_source_versions.csv"
    float_source.to_csv(copy,index=False)
    write_json(root/"audit/unlock_pit.json",{"status":"BLOCKED_DATA",
        "reason":"Hermes first/latest dates diverge, older quantities and schedule are missing for most revised rows; point observations from public notices do not restore complete issuer-history coverage, revision/cancellation or event dedup. Prior authorized AmazingData lacks original version publication timestamps.",
        "amazing_observed":old["P2"]["amazing"],"events_admitted":0,"completeness":"UNKNOWN",
        "denominator_source":"Hermes equ_shares_change is historical effective share capital source; it cannot reconstruct an unknown scheduled numerator. No later float is used.",
        "unit_policy":"shares, effective on D; batch totals and holder detail mutually exclusive"})
    return evidence
