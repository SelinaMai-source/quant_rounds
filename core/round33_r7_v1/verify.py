"""Independent reconciliation of the release account books and original E0."""
import numpy as np
import pandas as pd

from core.round27.io import write_json
from core.round30_r7_v1.baseline import read,verify_hash
from core.stock_readonly import sha256_file

from .contract import BASELINE_STRATEGY_ID,COSTS,E0,STAGES


def accounts(root):
    checked = []
    for stage,(start,end) in STAGES.items():
        for row in read(root/stage/"book_index.json"):
            x = row["experiment_id"]
            fee = row["fee"]
            p = root/stage/"books"/fee/x
            assert row["stage"]==stage
            if row["round33_type"]=="NATIVE_NEW":
                assert row["baseline_experiment_id"]==E0
            assert row["baseline_strategy_id"]==BASELINE_STRATEGY_ID and fee in COSTS
            for name,record in row["books"].items():
                verify_hash(p/name,record["sha256"])
            nav = pd.read_parquet(p/"nav.parquet")
            terminal = pd.read_parquet(p/"terminal.parquet")
            trade = pd.read_parquet(p/"trades.parquet")
            costs = pd.read_parquet(p/"costs.parquet")
            owners = pd.read_parquet(p/"orders.parquet")
            fills = owners.loc[owners.side.eq("buy")&owners.status.eq("FILLED")]
            assert nav.initial_valuation.sum()==1 and nav.initial_valuation.iloc[0]
            assert nav.total_asset.iloc[0]==300_000 and nav.market_value.iloc[0]==0
            assert nav.trade_date.is_monotonic_increasing and nav.trade_date.is_unique
            assert nav.iloc[1:].trade_date.between(pd.Timestamp(start),pd.Timestamp(end)).all()
            assert fills.signal_date.between(pd.Timestamp(start),pd.Timestamp(end)).all()
            assert fills.execution_date.between(pd.Timestamp(start),pd.Timestamp(end)).all()
            assert trade.actual_exit_date.le(pd.Timestamp(end)).all()
            assert terminal.entry_date.le(pd.Timestamp(end)).all()
            error = (nav.cash+nav.market_value-nav.total_asset).abs().max()
            np.testing.assert_allclose(error,0,rtol=0,atol=1e-7)
            np.testing.assert_allclose(terminal.market_value.sum(),nav.market_value.iloc[-1],rtol=0,atol=1e-6)
            np.testing.assert_allclose(trade.net_pnl.sum()+terminal.unrealized_pnl.sum(),
                                      nav.total_asset.iloc[-1]-300_000,rtol=0,atol=1e-5)
            np.testing.assert_allclose(costs[["commission","transfer_fee","stamp_tax"]].sum().to_numpy(),
                                      [row[n] for n in ("commission","transfer_fee","stamp_tax")],rtol=0,atol=1e-7)
            checked.append({"stage":stage,"fee":fee,"experiment":x,"buy_fills":len(fills),
                            "mark_and_cash_max_error":float(error),"ledger_files_verified":len(row["books"]),
                            "summary_sha256":sha256_file(p/"summary.json")})
    pd.DataFrame(checked).to_csv(root/"audit/native_reconciliation.csv",index=False)
    write_json(root/"audit/native_reconciliation.json",{"status":"PASS","accounts":len(checked),
        "tolerances":{"cash_plus_mark_to_nav":1e-7,"end_mark":1e-6,"net_lot_to_wealth":1e-5,"fees":1e-7}})


def models(project,root):
    """Physically check saved original and cached variant models, independently of NAV."""
    from .accounts import R30_COMMIT,ref_signal_identity
    from .contract import BASE,FEATURES,N3,digest
    from .inputs import verified_archive

    source_30=project/"result/round30_r7_v1"
    source_31=project/"result/round31_r7_v1"
    original=pd.read_csv(verified_archive(project,"round30_r7_v1","audit/original_models.csv",R30_COMMIT))
    old=pd.read_csv(verified_archive(project,"round30_r7_v1","audit/model_reuse_and_training.csv",R30_COMMIT))
    noise=pd.read_csv(verified_archive(project,"round31_r7_v1","audit/fit_rows_NOISE.csv",BASE))
    n3=old.query("variant=='N3' and head=='five'")
    inventory=[]
    for kind,df,parent,pth in (("R7_ORIGINAL",original,project,"model"),("N3_ARCHIVE",n3,project,"model_project_path"),
                 ("R31_NOISE_ARCHIVE",noise,source_31,"model_path")):
        for _,r in df.iterrows():
            f=parent/r[pth]
            verify_hash(f,r.model_sha256)
            inventory.append({"model_role":kind,"head":r["head"],"year":r["year"],"seed":r["seed"],
                "model_sha256":r.model_sha256,"path":str(f.relative_to(project))})
    train=read(verified_archive(project,"round30_r7_v1","audit/training.json",R30_COMMIT))
    n3_scopes=[train["scopes"][x] for x in ("five_N3.parquet","ten_base.parquet")]
    for name,h in zip(("five_N3.parquet","ten_base.parquet"),n3_scopes,strict=True):
        verify_hash(source_30/"private/scopes"/name,h)
    assert digest(n3_scopes)==ref_signal_identity(project,N3)["chain"]["model_identity"]
    r31=read(verified_archive(project,"round31_r7_v1","audit/fit_NOISE.json",BASE))
    verify_hash(source_31/"private/scopes/five_NOISE.parquet",r31["scope_sha256"])
    base=read(root/"audit/inherited_data.json")["baseline_scopes"]
    assert digest([r31["model_identity"],base["ten_base.parquet"]])==ref_signal_identity(project,"R31_NOISE_FIVE_ADD")["chain"]["model_identity"]
    new=[]
    for factor in FEATURES:
        p=root/"audit"/f"fit_rows_{factor}.csv"
        if not p.is_file():
            continue
        meta=read(root/"audit"/f"fit_{factor}.json")
        actual=pd.read_csv(p)
        assert len(actual)==meta["model_references"]
        assert actual.rank_invariance.all() and actual.fit_rows.gt(0).all()
        assert (pd.to_datetime(actual.label_maturity)<pd.to_datetime(actual.year.astype(str)+"-01-01")).all()
        for x in actual.itertuples(index=False):
            path=root/x.model_path
            verify_hash(path,x.model_sha256)
            inventory.append({"model_role":factor,"head":x.head,"year":x.year,"seed":x.seed,
                "model_sha256":x.model_sha256,"path":str(path.relative_to(project))})
        new.append({"factor":factor,**meta})
    pd.DataFrame(inventory).to_csv(root/"audit/model_manifest.csv",index=False)
    proof={"new_models":sum(x["actually_trained"] for x in new),"verified_original_models":len(original),
        "archive_n3_five_models":len(n3),"archive_noise_five_models":len(noise),
        "new_training":new,"Q2_missing_five_slots":45,"sue_models_refit":0}
    write_json(root/"audit/model_counts.json",proof)
    return proof
