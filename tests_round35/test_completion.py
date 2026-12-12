from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(PROJECT/"CoAlpha/.local/public-factor-v2/src"))

from coalpha.routing_campaign import evidence
from core.round35_r7_v1.completion.research import bootstrap, holm
from core.round35_r7_v1.router import decide
from core.round35_r7_v1.contract import E0,E1


def test_block_sampling_and_multiple_tests_are_positive_and_reproducible():
    values=np.r_[np.ones(50),np.zeros(50)]
    report=bootstrap(values,20,500)
    assert report==bootstrap(values,20,500) and report["p"]>=1/501
    assert report["blocks"]==5
    assert holm([.03,.02,.01])==[.04,.04,.03]


def test_development_evidence_purges_delayed_targets_at_each_fold():
    dates=pd.bdate_range("2018-01-01","2021-12-31")
    v=pd.DataFrame({"date":dates,"value":np.sin(np.arange(len(dates))/10.)})
    t=v.rename(columns={"value":"target"}).assign(
        label_end_time=dates+pd.Timedelta(days=28),target_end=dates+pd.Timedelta(days=27))
    view=evidence(v,t)
    assert len(view)==2 and all(x["train_label_end"]<str(x["year"]) for x in view)
    t.loc[t.label_end_time.gt("2021-12-31"),"target"]=-1e6
    assert view==evidence(v,t)


def test_real_action_is_distinct_from_check_and_state_hit():
    dates=pd.bdate_range("2018-01-01","2020-12-31")
    scores=np.arange(len(dates),dtype=float)
    s=pd.DataFrame({"date":dates,"signal_date":dates-pd.offsets.BDay(),
                    "available_at":dates-pd.Timedelta(hours=8)})
    v=s[["date"]].assign(value=scores)
    t=s[["date"]].assign(target=scores*1e-6,label_end_time=dates+pd.Timedelta(days=35),
                         target_end=dates+pd.Timedelta(days=28))
    m={E0:{},E1:{}}
    gate=decide(s,v,t,"monthly","2020-01-01",identity="sample",expert_training=m)
    g2=decide(s,v,t,"monthly","2020-01-01",identity="sample",expert_training=m,edge_floor=0.)
    assert gate.expert_id.eq(E0).all()
    assert g2.expert_id.eq(E1).any()
    assert sum(g2.actual_switch)==1
    assert int(g2.loc[g2.scheduled,"state_hit"].sum())>1
