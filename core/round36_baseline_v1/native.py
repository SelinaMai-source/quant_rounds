"""Bind original predictors and run actual paired native books."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd
import xgboost
import zyquant

from coalpha.state import freeze
from core.round27.io import write_json, write_parquet, write_text
from core.round28.train import frame_digest
from core.round30_r7_v1.accounts import verify_identity
from core.round30_r7_v1.baseline import KEYS, SIG, THRESHOLDS, apply_state, fit_panel, fuse, read, scale
from core.round30_r7_v1.contract import COSTS, S0, STAGES, digest
from core.round30_r7_v1.models import FACTORY, params
from core.round34_r7_v1.accounts import refit_head
from core.round35_r7_v1.contract import E0, HEADS, ablations
from core.round35_r7_v1.experts import replay_baseline, run_books
from core.round7.contract import CANDIDATE_CODE, SEEDS
from core.round7.risk import auction_and_style
from core.stock_readonly import sha256_file

PRIMARY, FIXED = "POLICY_RECOMPUTED", "E0_RISK_FIXED"
FIELDS = HEADS[0].features
SHARED = HEADS[1].features


def primary(field):
    return ("both_drop_" if field in SHARED else "five_drop_") + field


def configs():
    result = {E0: ()}
    result.update({code: ((head.name, (field,)),) for code, head, field in ablations()})
    result.update({primary(field): (("five", (field,)), ("ten", (field,))) for field in SHARED})
    assert len(result) == 41
    return result


def book_path(root, stage, fee, code, risk=PRIMARY):
    return root/stage/"books"/fee/(code if code == E0 else f"{code}__{risk}")


def bound_book(folder, *, version, fee, expect_engine=None):
    row = read(folder/"summary.json")
    assert row["status"] == "COMPLETE" and row["initial_nav"] == 300000
    assert row["data_version"] == version and row["fee"] == fee and row["baseline_strategy_id"] == CANDIDATE_CODE
    if expect_engine is not None:
        assert row["execution_identity"] == expect_engine
    if not verify_identity(row, folder):
        raise ValueError(f"Native ledger hash failed for {folder.name}")
    return row


def initial(repo, root, old):
    protocol = read(repo/"configs/round36_baseline_v1/audit.json")
    assert protocol["strategy"] == CANDIDATE_CODE and tuple(protocol["frozen_thresholds"]) == THRESHOLDS
    assert len(FIELDS) == 14 and tuple(x for x in FIELDS if x != "g0_amount_log") == SHARED
    freeze(root/"protocol.json", protocol)
    oldv2 = old/"completion_v2/r35_v2_20261212"
    manifest = read(oldv2/"reuse_manifest.json")
    old_returns = old/"factor_head_ablation_returns.csv"
    for label in ("factor_head_ablation_returns.csv","audit/ablations_complete.json",
                  "audit/e0_parity.json","audit/forced_expert_parity.json"):
        assert sha256_file(old/label) == manifest["source_artifacts"][label]
    assert read(old/"audit/ablations_complete.json")["variants"] == 27
    for path, checksum in manifest["execution_sources"].items():
        assert sha256_file(repo/path) == checksum
    sources = read(old/"audit/inherited_data.json")
    assert sources["data_version"] == manifest["data_version"]
    assert all(sha256_file(old/k) == v for k,v in sources["materialized"].items())
    for path in ("data", "private/scopes", f"private/strategies/{E0}", "audit/inherited_data.json",
                 "audit/preregistration.json", "audit/baseline_signal_manifest.json"):
        dst = root/path
        dst.parent.mkdir(exist_ok=True,parents=True)
        if not dst.exists():
            dst.symlink_to((old/path).resolve(),target_is_directory=(old/path).is_dir())
        assert dst.resolve() == (old/path).resolve()
    verified = {}
    for stage in STAGES:
        for fee in COSTS:
            source = old/stage/"books"/fee/E0
            checked = bound_book(source,version=manifest["data_version"],fee=fee)
            assert checked["books"]["nav.parquet"]["sha256"] == read(old/"audit/e0_parity.json")[f"{stage}/{fee}"]["nav_sha256"]
            verified[(stage,fee)] = checked
    rows = pd.read_csv(old_returns)
    accounts = rows[rows.type.eq("ACCOUNT")]
    assert accounts.groupby("stage").size().to_dict() == dict.fromkeys(STAGES,27)
    held = []
    for row in accounts.itertuples():
        code = f"{row.head}_drop_{row.field}"
        folder = old/row.stage/"books"/row.fee/code
        base = verified[(row.stage,row.fee)]
        actual = bound_book(folder,version=manifest["data_version"],fee=row.fee,expect_engine=base["execution_identity"])
        assert abs(actual["terminal_nav"]-row.drop_ending_nav) < 1e-7
        assert abs(base["terminal_nav"]-row.e0_ending_nav) < 1e-7
        held.append({"stage":row.stage,"experiment":code,"risk":FIXED,"fee":row.fee,
                     "e0_nav":row.e0_ending_nav,"drop_nav":row.drop_ending_nav,
                     "retention_cny":row.retention_cny,"retention_pp":row.retention_return*100,
                     "source":"Round35 matched S0 fixed-risk archive",
                     "book_sha256":sha256_file(folder/"summary.json")})
    write_text(root/"legacy_reused_accounts.csv",pd.DataFrame(held).to_csv(index=False))
    lines = ["| 本周可用状态 | 核验结果 |","|---|---|",
             f"| 基准 | {CANDIDATE_CODE}，Five 14 / Ten 13，14 唯一字段 |",
             f"| 数据版本 | `{manifest['data_version']}` |",
             "| 已核验 | Round35 固定 E0 风险的 27 个单头删减，各两阶段，54 份原生账本；E0 两阶段四费档 8 份 |",
             "| 进行中 | Round36 两头同删、重算风险、主排名、置换、分组和统计 |",
             "| 差值方向 | 完整 E0 减去删减，保留收益贡献正数表示保留有帮助 |",
             "| 证据 | [已核验账本索引](legacy_reused_accounts.csv) |","",
             "| 阶段 | 单头删除 | E0 终值（元） | 删除终值（元） | 保留利润（元） | 保留收益（百分点） |",
             "|---|---|---:|---:|---:|---:|"]
    lines += [f"| {a['stage']} | {a['experiment']} | {a['e0_nav']:,.2f} | {a['drop_nav']:,.2f} | "
              f"{a['retention_cny']:+,.2f} | {a['retention_pp']:+.2f} |" for a in held]
    write_text(root/"Baseline_V1_Verified_Legacy.md","\n".join(lines)+"\n")
    if not (root/"audit_status.json").is_file():
        write_text(root/"Baseline_V1_Factor_Analysis.md","\n".join(lines)+"\n")
    return protocol, manifest


def frozen_groups(root, protocol):
    cfg=protocol["correlation"]
    old = pd.read_parquet(root/"data/five_train.parquet",columns=[*KEYS,*FIELDS])
    old = old[old.trade_date.between(*cfg["period"])]
    records=[]
    for a,b in combinations(FIELDS,2):
        daily=[]
        for _,piece in old[[*KEYS,a,b]].dropna().groupby("trade_date"):
            if len(piece)>=cfg["minimum_names"] and piece[a].nunique()>1 and piece[b].nunique()>1:
                daily.append(piece[a].corr(piece[b],method="spearman"))
        records.append({"first":a,"second":b,"valid_days":len(daily),
                        "median_rho":float(np.median(daily)) if len(daily)>=cfg["minimum_days"] else None,
                        "median_abs_rho":float(np.median(np.abs(daily))) if len(daily)>=cfg["minimum_days"] else None})
    edges={(r["first"],r["second"]) for r in records if r["median_abs_rho"] is not None and
           abs(r["median_rho"])>=cfg["threshold"]}
    # Complete-link on the absolute median signed daily Spearman, deterministic baseline-field order.
    groups=[]
    for field in FIELDS:
        group=next((group for group in groups if all((peer,field) in edges for peer in group)),None)
        if group is None:
            groups.append([field])
        else:
            group.append(field)
    clusters=[g for g in groups if len(g)>1]
    possible=[r for r in records if r["median_rho"] is not None]
    pairs=sorted(possible,key=lambda r:(-abs(r["median_rho"]),r["first"],r["second"]))[:cfg["pair_budget"]]
    freeze(root/"groups.json",{"period":cfg["period"],"definition":"complete-link absolute median signed daily Spearman",
                              "groups":clusters,"pairs":pairs,"training_rows":len(old),
                              "training_dates":int(old.trade_date.nunique())})
    write_text(root/"correlations.csv",pd.DataFrame(records).to_csv(index=False))
    return {f"joint_drop_{'_'.join(group)}": tuple((head.name,tuple(f for f in head.features if f in group))
                    for head in HEADS if set(group)&set(head.features))
            for group in [*clusters,*[[r["first"],r["second"]] for r in pairs]]}


def predictor_inputs(repo,root,old,manifest):
    base={}
    drops={}
    identities={}
    for head in HEADS:
        full = old/f"private/scopes/{head.name}_base.parquet"
        assert sha256_file(full)==read(old/"audit/inherited_data.json")["baseline_scopes"][full.name]
        base[head.name]=pd.read_parquet(full)
        source=pd.read_parquet(root/f"data/{head.name}_train.parquet")
        fits={year:fit_panel(head,source,year) for year in range(2018,2027)}
        for field in head.features:
            code=f"{head.name}_drop_{field}"
            path=old/"private/experts"/code
            meta=read(path/"training.json")
            names=[x for x in head.features if x!=field]
            assert meta["features"]==names and meta["data"]==manifest["data_version"]
            assert sha256_file(path/"head.parquet")==meta["head_sha256"]
            assert {(m["year"],m["seed"]) for m in meta["models"]}=={(y,s) for y in fits for s in SEEDS}
            id_cache={}
            for m in meta["models"]:
                y=m["year"]
                if y not in id_cache:
                    id_cache[y]=frame_digest(fits[y][KEYS+[head.target,head.label_end_column,*names]])
                key=digest([id_cache[y],params(head,m["seed"]),names,sha256_file(FACTORY)])
                assert key==m["fit_id"] and sha256_file(old/m["path"])==m["model_sha256"]
            table=pd.read_parquet(path/"head.parquet")
            pd.testing.assert_frame_equal(table[SIG].sort_values(SIG).reset_index(drop=True),
                                         base[head.name][SIG].sort_values(SIG).reset_index(drop=True),check_exact=True)
            drops[(head.name,(field,))]=table
            identities[code]={"prediction":meta["head_sha256"],"receipt":sha256_file(path/"training.json"),
                              "models":len(meta["models"]),"mode":"verified_reuse_original_complete_case"}
        del source, fits
    return base,drops,identities


def fit_extra(repo,root,item):
    headname, removed = item
    head=next(h for h in HEADS if h.name==headname)
    label=f"r36_{headname}_drop_{'_'.join(removed)}"
    fields=[x for x in head.features if x not in removed]
    vals, models=refit_head(repo,root,head,fields,{},label,2018,2026,evaluation_labels=False)
    path=root/"private/predictions"/f"{label}.parquet"
    write_parquet(path,vals)
    write_json(path.with_suffix(".json"),{"fields":fields,"models":models,"prediction_sha256":sha256_file(path)})
    return item,vals


def run(repo,root,old,workers,*, core_only=False):
    cfg,old_manifest=initial(repo,root,old)
    anchor=root/"e0_parity.json"
    if not anchor.is_file():
        then=time.monotonic()
        proof=replay_baseline(old,root,workers,True)
        write_json(anchor,proof)
        write_json(root/"resource.json",{"eight_book_replay_seconds":time.monotonic()-then,
                  "peak_child_rss_kib":resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                  "single_archived_native_benchmark":read(old/"completion_v2/r35_v2_20261212/native_benchmark.json"),
                  "workers":workers,"xgboost":xgboost.__version__,"zyquant":zyquant.__version__,"python":sys.version.split()[0]})
    all_configs=configs()
    if not core_only:
        all_configs |= frozen_groups(root,cfg)
    base,drops,verified=predictor_inputs(repo,root,old,old_manifest)
    extras=sorted({part for parts in all_configs.values() for part in parts if part not in drops})
    if extras:
        with ProcessPoolExecutor(min(workers,len(extras)),mp_context=get_context("fork")) as pool:
            drops.update(pool.map(partial(fit_extra,repo,root),extras))
    basepath=root/"private/strategies"/E0
    market=pd.read_parquet(root/"data/context.parquet")
    risk_inputs=pd.read_parquet(root/"data/risk_panel.parquet")
    shared=auction_and_style(risk_inputs)
    e0risk=pd.read_parquet(basepath/"daily_risk.parquet")
    e0_alpha=fuse(base["five"],base["ten"],risk_inputs[SIG+["d1_open_gap"]])
    pd.testing.assert_frame_equal(e0_alpha,pd.read_parquet(basepath/"pre_risk_fused.parquet"),check_exact=True)
    base_identity=read(root/"audit/baseline_signal_manifest.json")
    reused=[]
    plans={}
    todo={}
    for code,parts in all_configs.items():
        if not parts:
            continue
        heads=base | {name:drops[(name,removed)] for name,removed in parts}
        alpha=fuse(heads["five"],heads["ten"],risk_inputs[SIG+["d1_open_gap"]])
        if len(parts)==1 and len(parts[0][1])==1:
            pd.testing.assert_frame_equal(alpha,pd.read_parquet(old/f"private/experts/{code}/fused.parquet"),check_exact=True)
        recomputed,state,rules=scale(alpha,market,shared,frozen=True)
        assert (rules["style_low_threshold"],rules["auction_high_threshold"])==THRESHOLDS
        frames={PRIMARY:(recomputed,state), FIXED:(apply_state(alpha,e0risk),e0risk)}
        folder=root/"private/states"/code
        write_parquet(folder/"top2.parquet",alpha.groupby("signal_date",sort=False).head(2))
        write_parquet(folder/"risk.parquet",state)
        endpoints=tuple(COSTS) if code in {primary(f) for f in FIELDS} else (S0,"S2_BUY_PLUS_20BP") if code.startswith("joint_drop_") else (S0,)
        for risk,(signals,dayrisk) in frames.items():
            if risk==FIXED and code.startswith("joint_drop_"):
                continue
            name=f"{code}__{risk}"
            plans[name]=(signals,base_identity | {"model_identity":digest([parts,frame_digest(alpha)]),
                         "risk_state_sha256":frame_digest(dayrisk),"risk_mode":risk})
            for stage in STAGES:
                for fee in endpoints:
                    origin=old/stage/"books"/fee/code
                    dest=book_path(root,stage,fee,code,risk)
                    if risk==FIXED and len(parts)==1 and len(parts[0][1])==1 and origin.is_dir():
                        row=bound_book(origin,version=old_manifest["data_version"],fee=fee)
                        assert row["model_identity"]==digest([code,verified[code]["prediction"]])
                        if not dest.exists():
                            dest.parent.mkdir(exist_ok=True,parents=True)
                            dest.symlink_to(origin.resolve(),target_is_directory=True)
                        assert dest.resolve()==origin.resolve()
                        reused.append({"stage":stage,"fee":fee,"code":code,"risk":risk,
                                       "receipt":sha256_file(origin/"summary.json")})
                    else:
                        todo.setdefault(stage,{}).setdefault(fee,[]).append(name)
    if todo:
        run_books(root,STAGES,plans,todo,workers,True)
    write_json(root/"reuse_manifest.json",{"original":old_manifest,"verified_single_head":verified,
              "reused_books":reused,"baseline_replayed_books":8,"strategy":CANDIDATE_CODE,
              "extra_fit_heads":len(extras),"input_mapping":{"g0_amount_log BOTH":"five_drop_g0_amount_log"},
              "dependency_versions":{"xgboost":xgboost.__version__,"zyquant":zyquant.__version__},
              "configurations":all_configs})
