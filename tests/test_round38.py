"""Reproducible invariants on the private run and public definition contracts."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'scripts'))
from run_round38 import ROOT,OLD,read,KEYS,panel,build
from core.round37_core_pool.experiment import BASE,core_design
from core.round38_factor_v3.discovery import PAIRS,select
from core.round38_factor_v3.recipes import recipes

def test_distinct_configs():
    designs=core_design()
    assert len(designs)==len(set(designs.values()))==72
    assert BASE not in designs.values()
    assert all(len(h)==4 for h in designs['k4_both'])

def test_full_catalog_and_lags():
    catalog=recipes()
    assert len(catalog)==66
    with np.load(ROOT/'private/history.npz') as history:
        sample=pd.DataFrame({k:history[k][12000,::-1] for k in history.files})
    modified=sample.copy()
    modified.iloc[-1]*=2
    for name,row in catalog.items():
        if '_p' not in name:
            continue
        local={'__builtins__':{}}
        exec(row['definition']['code'],local)
        x,y=[local['factor'](s).iloc[-1] for s in [sample,modified]]
        np.testing.assert_allclose(x,y,equal_nan=True)

def test_screen_independent_of_diagnostic_outcomes():
    data=panel()
    stats=pd.read_csv(ROOT/'ic.csv')
    corr=pd.read_csv(ROOT/'rank_correlation.csv',index_col=0)
    decision=read(ROOT/'selection.json')
    for delta in [-999.,999.]:
        stats.loc[stats.period.eq('diagnostic'),['positive_years','days','ic']]=delta
        assert select(data,stats,corr)==decision
    for group in decision['combinations']:
        for a in group:
            for b in group:
                assert a==b or abs(corr.at[a,b])<.4

def test_annual_projection_and_maturity():
    x=pd.read_csv(ROOT/'coefficients.csv')
    assert len(x)==67*2*9 and (pd.to_datetime(x.mature_through).dt.year<x.year).all()
    assert np.isfinite(x.beta).all()
    assert len(pd.read_csv(ROOT/'boundary.csv'))==67*2*2

def test_joins_preserve_eligibility_and_primary_model():
    conf,overlay=build()
    assert len(conf)==261
    for i,h in enumerate(['five','ten']):
        orig=pd.read_parquet(OLD/f'private/scopes/{h}_base.parquet')
        new=overlay[i,('resid_hhi_d',)]
        pd.testing.assert_frame_equal(orig.drop(columns='score'),new.drop(columns='score'))
        assert new.score.notna().all()
        assert (new.score!=orig.score).any()
    assert read(ROOT/'market_check.json')['field_mismatches']=={}
