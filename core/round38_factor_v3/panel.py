"""Compute the versioned local formula catalog on aligned finite histories."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import pandas as pd
from core.round38_factor_v3.history import ROOT,KEYS,freeze,sha256_file,write_parquet
from core.round38_factor_v3.recipes import recipes
from core.round37_core_pool.experiment import read

def one(item):
    # Only repository-owned templates. No remote response or external source is executed.
    name,row=item
    definition=row['definition']
    namespace={'__builtins__':{}}
    exec(compile(definition['code'],'<reviewed-catalog>','exec'),namespace)
    calculate=namespace['factor']
    values=calculate(HISTORY).to_numpy()[60::61].copy()
    w=definition['window']
    for i in np.linspace(0,len(values)-1,17,dtype=int):
        tail=HISTORY.iloc[(i+1)*61-w:(i+1)*61]
        check=calculate(tail).iloc[-1]
        np.testing.assert_allclose(values[i],check,atol=1e-8,rtol=1e-6,equal_nan=True)
    return name,np.where(np.isfinite(values),values,np.nan)

def build():
    global HISTORY
    sources=read(ROOT/'sources.json')
    for name,tag in [('history.npz','history_sha'),('keys.parquet','key_sha')]:
        assert sha256_file(ROOT/'private'/name)==sources[tag]
    keys=pd.read_parquet(ROOT/'private/keys.parquet')
    with np.load(ROOT/'private/history.npz') as matrix:
        HISTORY=pd.DataFrame({k:matrix[k][:,::-1].reshape(-1) for k in matrix.files})
    bank=recipes()
    freeze(ROOT/'recipes.json',bank)
    with ProcessPoolExecutor(6,mp_context=get_context('fork')) as pool:
        panel=pd.DataFrame(dict(pool.map(one,bank.items())),index=pd.MultiIndex.from_frame(keys))
    assert panel.index.is_unique
    print(panel.shape,panel.notna().mean().min(),flush=True)
    write_parquet(ROOT/'private/extras.parquet',panel.reset_index())

if __name__=='__main__':
    build()
