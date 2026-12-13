"""Paired time-series growth, common stationary blocks and Holm adjustment."""

import numpy as np
from scipy.special import ndtr
from scipy.stats import rankdata


def holm(pvalues):
    p=np.asarray(pvalues,dtype=float)
    order=np.argsort(p)
    adj=np.empty(len(p))
    adj[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return adj


def hac_p(values, lag):
    n=len(values)
    if n<lag+2:
        return np.nan
    centered=values-values.mean()
    gamma=centered@centered/n
    for k in range(1,lag+1):
        gamma+=2*(1-k/(lag+1))*(centered[k:]@centered[:-k]/n)
    if gamma<=0:
        return 1. if abs(values.mean())<1e-15 else np.nan
    return float(2*ndtr(-abs(values.mean())/np.sqrt(gamma/n)))


def stationary_strata(values, years, *, length, draws, seed):
    rng=np.random.default_rng(seed)
    total=np.zeros((draws,values.shape[1]))
    for year in np.unique(years):
        data=values[years==year]
        n=len(data)
        cells=np.arange(draws)
        at=rng.integers(n,size=draws)
        for t in range(n):
            if t:
                recycle=cells[rng.random(draws)<1/length]
                at=(at+1)%n
                at[recycle]=rng.integers(n,size=len(recycle))
            total+=data[at]
    return total/len(values)


def comparisons(matrix,years,fields,config):
    assert matrix.shape==(len(years),len(fields)) and np.isfinite(matrix).all()
    values=np.array([hac_p(matrix[:,i],config["hac_lag"]) for i in range(len(fields))])
    adjusted=holm(np.nan_to_num(values,nan=1.))
    outputs=[]
    for block in config["blocks"]:
        draws=stationary_strata(matrix,years,length=block,draws=config["stationary_draws"],seed=config["seed"])
        ranks=rankdata(-draws,method="average",axis=1)
        lower,upper=np.quantile(draws,[.025,.975],axis=0)
        rlo,rmed,rhi=np.quantile(ranks,[.025,.5,.975],axis=0)
        for i,field in enumerate(fields):
            outputs.append({"field":field,"block":block,"observations":len(years),
                 "bp_per_day":matrix[:,i].mean()*10000,"annual_log_growth_pp":matrix[:,i].mean()*25200,
                 "ci_low_bp":lower[i]*10000,"ci_high_bp":upper[i]*10000,
                 "p_hac":values[i],"p_holm":adjusted[i] if np.isfinite(values[i]) else np.nan,
                 "rank_median":rmed[i],"rank_low":rlo[i],"rank_high":rhi[i],
                 "top3_probability":float((ranks[:,i]<=3).mean())})
    return outputs
