"""Source manifest and fixed candidate admission."""
from datetime import datetime,timezone
import pandas as pd

from core.round27.io import write_json,write_parquet
from core.round30_r7_v1.baseline import read,verify_hash
from core.round31_r7_v1.inputs import keys
from core.stock_readonly import sha256_file

from . import ear,source_audit
from .contract import FEATURES


def materialize(project,root,resume):
    q1,q2=(root/"audit"/f"factor_{f}.json" for f in ("Q1","Q2"))
    if not (resume and q1.is_file() and q2.is_file() and (root/"audit/data_manifest.csv").is_file()):
        additional=[]
        try:
            schema=source_audit.hermes_schema(root)
            additional.append({"source":"Hermes current metadata","query":source_audit.QUERY,
                  "file":str(schema.relative_to(project)),"sha256":sha256_file(schema),
                  "rows":len(pd.read_csv(schema,sep="\t")),"vintage":"Actual schema inspected",
                  "local_delivery_utc":datetime.fromtimestamp(schema.stat().st_mtime,timezone.utc).isoformat()})
        except RuntimeError:
            additional.append({"source":"Hermes current metadata","vintage":"HTTP failed twice; verified previous physical extracts still available"})
        docs=source_audit.sample_originals(root)
        for k,d in docs.items():
            fields={"source":k,"query":d["source"],"vintage":d["status"]}
            if d["status"]=="ACQUIRED":
                path=root/d["local_file"]
                fields.update({"file":str(path.relative_to(project)),"sha256":d["sha256"],"rows":1,
                              "local_delivery_utc":datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).isoformat()})
            additional.append(fields)
        financial,traces = source_audit.financial(project,root)
        unlock = source_audit.unlock(project,root)
        if not q1.is_file():
            ear.materialize(project,root,financial)
        panel=keys(root)
        panel[FEATURES["Q2"]]=float("nan")
        panel["status"]="UNKNOWN_ORIGINAL_SCHEDULE"
        path=root/"factors/Q2.parquet"
        write_parquet(path,panel)
        write_json(q2,{**read(root/"audit/unlock_pit.json"),"rows":len(panel),"finite":0,"sha256":sha256_file(path)})
        coverage=panel.groupby(panel.trade_date.dt.year).size().rename("rows_unknown").to_frame()
        coverage=coverage.assign(verified_rows=0,admitted_independent_events=0,verified_nonzero_rows=0,
            coverage_status="UNKNOWN_VINTAGES",verified_fraction=0.)
        coverage.to_csv(root/"factors/unlock_coverage_by_year.csv")
        m=project/"result/round32_r7_v1/data/market_delay_inputs.parquet"
        additional.append({"source":"R32 verified full historical A-share equal-weight sum and count", "query":"read-only pinned round32 archive; exclude self via same valid trade criterion",
                           "file":str(m.relative_to(project)),"sha256":sha256_file(m),"rows":len(pd.read_parquet(m)),
                           "period":"2013 warm-up calendar through 2026-11-30; valid market from 2014-05",
                           "vintage":"archived close availability, original normalized quotations"})
        pd.DataFrame(traces+unlock+additional).to_csv(root/"audit/data_manifest.csv",index=False)
        write_json(root/"audit/data_manifest.json",{"rows":len(traces+unlock+additional),"sha256":sha256_file(root/"audit/data_manifest.csv"),
            "new_originals":sum(x["status"]=="ACQUIRED" for x in docs.values()),"new_market_downloads":0,
            "external_market_partitions_manifest":"round32_r7_v1/audit/price_input_partitions.csv",
            "q2_missing":"Historical original announced schedule, quantity and amendment coverage"})
    result={}
    for factor,where in (("Q1",q1),("Q2",q2)):
        proof=read(where)
        verify_hash(root/"factors"/f"{factor}.parquet",proof["sha256"])
        result[factor]=proof["status"]
    release={"q1":read(q1)["sha256"],"q2":read(q2)["sha256"],"sources":sha256_file(root/"audit/data_manifest.csv")}
    f=root/"audit/data_freeze.json"
    if f.is_file():
        assert read(f)["inputs"]==release
    else:
        write_json(f,{"frozen_utc":datetime.now(timezone.utc).isoformat(),"inputs":release})
    return result
