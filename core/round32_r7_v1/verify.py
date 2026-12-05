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
            assert row["stage"]==stage and row["baseline_experiment_id"]==E0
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
