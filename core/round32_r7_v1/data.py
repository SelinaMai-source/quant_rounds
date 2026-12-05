"""Materialize qualified inputs, and leave an evidence trail for rejected feeds."""
from datetime import datetime,timezone
from hashlib import sha256

import numpy as np
import pandas as pd

from core.round27.io import copy_file,write_json,write_parquet
from core.round30_r7_v1.baseline import read,verify_hash
from core.round31_r7_v1.inputs import keys
from core.stock_readonly import sha256_file

from . import bonds,delay,sources
from .contract import FIELDS,REPO,STATES


def noise(day,code):
    return int(sha256(f"R32_NOISE_V1|{day:%Y-%m-%d}|{code}".encode()).hexdigest()[:13],16)/16**13


def prepare_noise(root):
    frame = keys(root)
    frame[FIELDS["NOISE"]] = [noise(d,c) for d,c in zip(frame.trade_date,frame.instrument_id,strict=True)]
    file = root/"factors/NOISE.parquet"
    write_parquet(file,frame)
    write_json(root/"audit/factor_NOISE.json",{"status":"COMPLETE","sha256":sha256_file(file),"stock_days":len(frame)})


def unlock_evidence(root):
    """Use raw row versions only for source validation, never reconstruct unknown dates."""
    rows = []
    for name in sources.EVENT_TABLES:
        p = root/"cache"/f"{name}.tsv"
        if not p.is_file():
            continue
        f = pd.read_csv(p,sep="\t",low_memory=False,na_values=r"\N")
        revised = f["PUBLISH_DATE"].notna()&f["INTL_PUBLISH_DATE"].notna()&f["PUBLISH_DATE"].ne(f["INTL_PUBLISH_DATE"])
        restore = int((revised&f.ID.duplicated(keep=False)).sum())
        rows.append({"source":name,"raw_hash":sha256_file(p),"rows":len(f),"unique_record_ids":int(f.ID.nunique()),
                     "first_and_latest_disagree":int(revised.sum()),"differing_date_rows_with_any_second_physical_record":restore,
                     "deleted":int(f._is_deleted.sum()),"publication_start":str(f.PUBLISH_DATE.dropna().min()),
                     "publication_end":str(f.PUBLISH_DATE.dropna().max()),
                     "first_date_missing":int(f.INTL_PUBLISH_DATE.isna().sum())})
    table = pd.DataFrame(rows)
    table.to_csv(root/"audit/unlock_source_versions.csv",index=False)
    alternatives = read(root/"audit/amazing_probe.json")
    why = ("Hermes physical tables expose a compacted latest-event archive; original versus latest dates diverge and "
           "first-version dates/quantities, delayed and cancelled versions and complete known no-event coverage cannot be reconstructed. "
           "Authorized AmazingData get_equity_restricted has final listing date, amount and announcement yes/no but no version timestamp. "
           "No configured Tushare account was detected.")
    f = keys(root)
    for col in [FIELDS["P2"],*STATES["P2"]]:
        f[col] = np.nan
    f["status"] = "UNKNOWN_PIT_VINTAGE"
    path = root/"factors/P2.parquet"
    write_parquet(path,f)
    write_json(root/"audit/factor_P2.json",{"status":"BLOCKED_PIT","reason":why,"stock_days":len(f),"finite":0,
        "sha256":sha256_file(path),"hermes":rows,"amazing":alternatives.get("get_equity_restricted"),
        "admitted_independent_events":0,"unknown_is_not_no_event":True})


def materialize(project,root,resume):
    sources.probe(root)
    sources.extended_probe(root)
    sources.unlock_download(root)
    sources.amazing_probe(root,project)
    steps = {"P1":lambda: bonds.materialize(project,root),"P2":lambda: unlock_evidence(root),
             "P3":lambda: delay.materialize(project,root),"NOISE":lambda:prepare_noise(root)}
    out = {}
    for factor,step in steps.items():
        meta = root/"audit"/f"factor_{factor}.json"
        if not (resume and meta.is_file()):
            if factor=="P1":
                sources.download_bonds(root)
            step()
        m = read(meta)
        verify_hash(root/"factors"/f"{factor}.parquet",m["sha256"])
        out[factor] = m
    write_json(root/"audit/pit_audit.json",out)
    doc = REPO/"configs/round32_r7_v1/availability_policy.md"
    verify_hash(doc,read(root/"audit/availability_freeze.json")["sha256"])
    copy_file(root/"availability_policy.md",doc)
    missing = []
    for group,m in out.items():
        for why,n in m.get("missing_causes",{}).items():
            if why!="OK":
                missing.append({"factor":group,"reason":why,"stock_days":n})
        if m["status"].startswith("BLOCKED"):
            missing.append({"factor":group,"reason":m.get("reason",m["status"]),"stock_days":m["stock_days"]})
    pd.DataFrame(missing,columns=["factor","reason","stock_days"]).to_csv(root/"audit/missing_data.csv",index=False)
    inventory = []
    for path in sorted((root/"cache").rglob("*")):
        if path.suffix not in (".tsv",".parquet") or not path.is_file():
            continue
        import pyarrow.parquet as pq
        if path.suffix==".tsv":
            with path.open("rb") as src:
                n=sum(1 for _ in src)-1
        else:
            n=pq.ParquetFile(path).metadata.num_rows
        cb = path.parent.name=="bonds"
        inventory.append({"file":str(path.relative_to(root)),"source":"AmazingData" if cb or path.name.startswith("amazing") else "Hermes HTTP",
                          "query_or_api":path.stem.split("_")[0] if cb else path.stem, "row_count":n,"bytes":path.stat().st_size,
                          "sha256":sha256_file(path),"coverage":"2014-01-01 to 2026-11-30 query" if cb else "see source and factor audit",
                          "units":"CNY amount, SH volume lots / SZ units, daily close per bond" if cb else "shares for unlock volume; native fields otherwise",
                          "vintage":"observed daily tape or issuance terms" if cb else "raw pull; read admission and history proof in PIT audit"})
    pd.DataFrame(inventory).to_csv(root/"audit/data_manifest.csv",index=False)
    write_json(root/"audit/data_manifest.json",{"files":len(inventory),"bytes":sum(r["bytes"] for r in inventory),
        "manifest_sha256":sha256_file(root/"audit/data_manifest.csv"),"p3_partitions":out["P3"]["raw_archive_manifest_sha256"],
        "p1_parent_issuer_mapping_sha256":sha256_file(project/"result/round31_r7_v1/cache/issuer_listing.tsv")})
    source_files = ("factor_P1.json","factor_P2.json","factor_P3.json","factor_NOISE.json",
                    "bond_download.json","data_manifest.csv","availability_freeze.json")
    freeze = root/"audit/input_versions_frozen.json"
    hashes = {name:sha256_file(root/"audit"/name) for name in source_files}
    if freeze.is_file():
        if read(freeze)["input_artefacts"]!=hashes:
            raise RuntimeError("Physical sources differ from the frozen Round32 evidence")
    else:
        write_json(freeze,{"frozen_utc":datetime.now(timezone.utc).isoformat(),
             "registration":read(root/"audit/preregistration.json")["sha256"],
             "purpose":"Attach physical source revisions and factor result hashes before reading candidate account outcomes",
             "input_artefacts":hashes,"p3_market":out["P3"]["market_input_sha256"]})
    return {p:m["status"] for p,m in out.items()}
