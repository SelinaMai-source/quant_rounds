import numpy as np
import pandas as pd
from sklearn.metrics import ndcg_score

from core.round36_baseline_v1.native import FIELDS, configs, primary
from core.round36_baseline_v1.prediction import ndcg, permute_indices
from core.round36_baseline_v1.statistics import holm, stationary_strata


def test_core_configuration_identity():
    variants=configs()
    assert len(variants)==41 and len(FIELDS)==14
    assert primary("g0_amount_log")=="five_drop_g0_amount_log"
    assert len({primary(f) for f in FIELDS})==14


def test_ndcg_handles_saved_ranker_score_ties():
    data=pd.DataFrame({"trade_date":[0]*4,"instrument_id":list("ABCD"),
                       "relevance":[4,2,1,0], "score":[1,1,.5,0]})
    score,n=ndcg(data,2)
    assert n==1
    assert np.isclose(score,ndcg_score([data.relevance],[data.score],k=2))


def test_permutations_and_stationary_shared_draws():
    dates=np.array([1,1,1,2,2,3])
    mapping=permute_indices(dates,np.random.default_rng(36))
    np.testing.assert_array_equal(dates[mapping],dates)
    values=np.column_stack((dates, dates*2))
    draws=stationary_strata(values,dates,length=20,draws=20,seed=36)
    np.testing.assert_allclose(draws[:,1],draws[:,0]*2)
    assert np.allclose(holm([.01,.02,.5]),[.03,.04,.5])
