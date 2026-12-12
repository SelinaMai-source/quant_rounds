"""Export figures from checked native tables and decision events."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import pandas as pd

from core.round35_r7_v1.contract import E1, S0
from . import ledger_runs as ledger


def _save(fig,folder,name):
    folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/f"{name}.png",dpi=160,bbox_inches="tight")
    plt.close(fig)


def run(legacy,root):
    folder=root/"private/isolated_reports/figures"
    values=pd.read_csv(legacy/"factor_head_ablation_returns.csv")
    annual=values.loc[values.type.eq("YEAR_CASH_RESET")].copy()
    annual["model_field"]=annual["head"]+" / "+annual["field"]
    chart=annual.pivot(index="model_field",columns="period",values="retention_return")*100
    fig,ax=plt.subplots(figsize=(10,11))
    upper=max(abs(chart.to_numpy().min()),abs(chart.to_numpy().max()))
    im=ax.imshow(chart,aspect="auto",cmap="RdBu",vmin=-upper,vmax=upper)
    ax.set_xticks(range(len(chart.columns)),chart.columns)
    ax.set_yticks(range(len(chart.index)),chart.index,fontsize=7)
    ax.set_title("R7 field retention advantage | independent 300k annual books, S0")
    fig.colorbar(im,ax=ax,label="E0 minus deletion (return in percentage points)")
    _save(fig,folder,"annual_retention_heatmap")
    e=values.loc[values.type.eq("MONTH_CONTINUOUS") & values["head"].eq("five")
                  & values["field"].eq("h4_large_net_to_turnover")].copy()
    fig,ax=plt.subplots(figsize=(12,3.8))
    ax.bar(pd.to_datetime(e.period),e.drop_minus_e0*100,width=22,color=e.drop_minus_e0.map(
        lambda v:"#27779b" if v>=0 else "#a74642"))
    ax.axhline(0,c="#555",lw=.8)
    ax.set_title("Static E1 minus E0 by month | original fees, phase reset in 2026")
    ax.set_ylabel("Return difference (pp)")
    _save(fig,folder,"expert_monthly_delta")
    decision=pd.read_csv(root/"legacy_pilot_decisions.csv",parse_dates=["entry_date"])
    sample=decision[decision["mode"].eq("G2") & decision.scheduled]
    fig,axis=plt.subplots(2,1,sharex=True,figsize=(10,5),gridspec_kw={"height_ratios":[2,1]})
    axis[0].plot(sample.entry_date,sample.state_value,marker=".",label="state at check")
    axis[0].step(sample.entry_date,sample.threshold,where="post",label="training quantile")
    axis[0].legend(frameon=False)
    changes=decision.loc[decision["mode"].eq("G2") & decision.actual_switch]
    axis[1].step(sample.entry_date,sample.expert_id.eq(E1),where="post")
    for d in changes.entry_date:
        axis[1].axvline(d,color="#888",ls=":",lw=1)
    axis[1].set_yticks([0,1],["E0","E1"])
    axis[0].set_title("Legacy formula counterfactual | G2 monthly development checks, 2020–2021")
    _save(fig,folder,"legacy_state_action")
    fig,axis=plt.subplots(2,1,sharex=True,figsize=(10,5))
    for name in ("STATIC_E0__FIXED","STATIC_E1__FIXED",
                 ledger.identity("G2",ledger.LEGACY_FACTOR,"monthly","fixed")):
        n=ledger.nav(root,"legacy_v2_pilot",name,S0)
        label=name if name.startswith("STATIC") else "legacy G2 retrospective"
        axis[0].plot(n.trade_date,n.total_asset,label=label)
        axis[1].plot(n.trade_date,n.drawdown*100,label=label)
    axis[0].legend(frameon=False)
    axis[0].set_ylabel("NAV (CNY)")
    axis[1].set_ylabel("Drawdown (%)")
    axis[0].set_title("Native 300k development accounts | S0, 2020–2021")
    _save(fig,folder,"legacy_native_nav_drawdown")
