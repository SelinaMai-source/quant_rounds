"""Read and extend the frozen historical discovery archive."""

import numpy as np
import pandas as pd

from coalpha.factor import Factor, Sandbox
from coalpha.routing import mask_missing
from core.round27.io import write_text


def registry(root, entries):
    data = [{k: v for k, v in item.items() if k not in ('definition', 'private_response', 'values_path')}
            for item in entries]
    table = pd.DataFrame(data, columns=['slot', 'attempt', 'family', 'factor_id', 'status', 'reason',
                                      'ast_hash', 'source_sha256', 'historical_warmup', 'fields', 'levels',
                                      'clock', 'development_gate', 'dev_excess_cny'])
    write_text(root / 'state_factor_registry.csv', table.to_csv(index=False))
    write_text(root / 'novelty_audit.csv', pd.DataFrame([
        {k: x.get(k) for k in ('slot', 'attempt', 'family', 'factor_id', 'status', 'reason', 'correlations')}
        for x in entries]).to_csv(index=False))


def extend(root, framework, outcomes, state, last):
    sandbox = Sandbox(framework)
    result = {}
    for key, candidate in outcomes.items():
        spec = Factor.from_dict(candidate['definition'])
        panel = state.loc[state.date.le(last), ['date', *spec.fields]]
        computed = mask_missing(spec, panel, sandbox.compute(spec, panel))
        prefix = pd.read_parquet(candidate['values_path']).set_index('date').value
        extended = computed.set_index('date').value.reindex(prefix.index)
        if not np.allclose(prefix, extended, equal_nan=True, rtol=1e-8, atol=1e-10):
            raise ValueError(f'Decision-state historical prefix changed for {key}')
        result[key] = computed
    return result
