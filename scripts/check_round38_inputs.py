"""Direct cross-checks on the private frozen market and daily-bar source."""
from run_round38 import ROOT,OLD,KEYS,panel,pd,PROJECT,DS
from core.round38_factor_v3.history import sha256_file,write_json
from core.round38_factor_v3.discovery import PAIRS
import numpy as np

def check():
    fields=['open','high','low','close','pre_close','limit_up','limit_down','volume']
    keys=pd.read_parquet(ROOT/'private/keys.parquet')
    data=panel()
    assert pd.MultiIndex.from_frame(keys).equals(data.index)
    keep=keys.trade_date.ge('2018-01-01')
    current=keys.loc[keep].reset_index(drop=True)
    market=OLD/'data/market.parquet'
    matches=0
    verified={}
    discrepancies={}
    with np.load(ROOT/'private/history.npz') as raw:
        for year,cohort in current.groupby(current.trade_date.dt.year):
            bars=pd.read_parquet(market,columns=KEYS+fields,filters=[
                ('trade_date','>=',pd.Timestamp(year,1,1)),('trade_date','<',pd.Timestamp(year+1,1,1))])
            actual=cohort.merge(bars,on=KEYS,how='left',validate='one_to_one')
            selected=keys.trade_date.dt.year.eq(year)
            matches+=int(actual.close.notna().sum())
            for k in fields:
                observed=actual[k].to_numpy(dtype=float,na_value=np.nan)
                expected=raw[k][selected,0]
                different=~np.isclose(observed,expected,rtol=1e-9,atol=1e-9,equal_nan=True)
                if different.any():
                    discrepancies[str(year)+'_'+k]=int(different.sum())
            verified[str(year)]={'observations':len(actual),'matched':int(actual.close.notna().sum()),
                'turnover_coverage':float(np.isfinite(raw['turnover_rate'][selected,0]).mean()),
                'median_turnover':float(np.nanmedian(raw['turnover_rate'][selected,0]))}
    result={'market_sha256':sha256_file(market),'fields':fields,'yearly':verified,'field_mismatches':discrepancies,
        'expected_rows':len(current),'matched_rows':matches}
    write_json(ROOT/'market_check.json',result)
    print(result['expected_rows'],matches,discrepancies)
    assert not discrepancies and len(current)==matches

if __name__=='__main__':
    check()
