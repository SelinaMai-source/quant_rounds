"""Maturity-aware shadow executions for the fixed experts."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from coalpha.routing import future_target
from core.local_executor import round7_fixed_sleeve_config, run_local_fixed_sleeve_backtest
from core.round27.io import write_json, write_parquet
from core.round30_r7_v1.baseline import read
from core.round30_r7_v1.contract import digest
from core.stock_readonly import sha256_file

from .contract import BUDGET, DEVELOPMENT, E0, E1, EXTENSION, HORIZON, ORACLE_FLOOR, PILOT, S0, STAGES
from .experts import setup

_MARKET = None
MISSING = {'unavailable_bar', 'bar_missing', 'missing_bar'}
ASOF = pd.Timestamp(EXTENSION[1])
CLOSE = pd.Timedelta(hours=16)


def _cash(reason, available):
    return {'status': reason, 'available_at': available, 'pnl': 0.0, 'fills': 0, 'rejects': 0, 'closed': []}


def _unknown(status):
    return {'status': status, 'available_at': pd.NaT, 'pnl': np.nan, 'fills': 0, 'rejects': 0, 'closed': []}


def _shadow(signal, entry, top, budget_multiplier):
    if top.empty:
        return _cash('NO_OPPORTUNITY', entry + CLOSE)
    if not np.isfinite(budget_multiplier):
        return _unknown('MISSING_RISK_INPUT')
    if budget_multiplier == 0:
        return _cash('RISK_CASH', entry + CLOSE)
    if any((entry, ticker) not in _MARKET.market_lookup.index for ticker in top.instrument_id):
        return _unknown('MISSING_QUOTE')
    calendar = _MARKET.calendar
    start = calendar.get_loc(signal)
    final = calendar.get_loc(ASOF)
    if start + 2 > final:
        return _unknown('PENDING')
    end = min(start + 20, final)
    top = top.assign(allocation_multiplier=budget_multiplier)
    while True:
        result = run_local_fixed_sleeve_backtest(
            top, _MARKET, config=round7_fixed_sleeve_config(),
            start_date=signal, end_date=calendar[end], validation_hooks={'allow_terminal_open': True},
        )
        live = result['nav'].iloc[-1].market_value > 0
        if not live or end == final:
            break
        end = min(final, start + 2 * (end - start))
    rejected = result['rejections']
    if 'reason' in rejected and rejected.reason.isin(MISSING).any():
        return _unknown('MISSING_EXECUTION_BAR')
    if live:
        return _unknown('PENDING')
    fills = result['trades']
    if fills.empty:
        receipt = _cash('LEGAL_REJECTION', entry + CLOSE)
    else:
        last = fills.actual_exit_date.max()
        if any((day, trade.instrument_id) not in _MARKET.market_lookup.index
               for trade in fills.itertuples(index=False)
               for day in calendar[(calendar >= trade.entry_date) & (calendar <= trade.actual_exit_date)]):
            return _unknown('MISSING_HOLD_BAR')
        pnl = fills.sell_proceeds - fills.buy_cost + fills.cash_dividend
        receipt = {'status': 'VALID', 'available_at': last + CLOSE, 'pnl': float(pnl.sum()),
                   'fills': len(fills), 'closed': sorted(fills.instrument_id.astype(str).tolist()), 'rejects': 0}
    if 'event' in rejected:
        receipt['rejects'] = int(rejected.event.eq('buy_rejected').sum())
    return receipt


def _one(task):
    signal, entry, multiplier, e0, e1 = task
    a, b = (_shadow(signal, entry, frame, multiplier) for frame in (e0, e1))
    usable = pd.notna(a['available_at']) and pd.notna(b['available_at'])
    return {'signal_date': signal, 'entry_date': entry, 'multiplier': multiplier,
            **{'e0_' + key: x for key, x in a.items()},
            **{'e1_' + key: x for key, x in b.items()},
            'edge': (b['pnl'] - a['pnl']) / BUDGET if usable else np.nan,
            'available_at': max(a['available_at'], b['available_at']) if usable else pd.NaT,
            'top2_changed': tuple(e0.instrument_id) != tuple(e1.instrument_id)}


def _daily_top(path):
    frame = pd.read_parquet(path)
    ranked = frame.sort_values(['signal_date', 'score', 'instrument_id'], ascending=[True, False, True])
    return ranked, dict(tuple(ranked.groupby('signal_date', sort=False)))


def _static_reconciliation(root, pairs):
    stage = next(iter(STAGES))
    folder = root / stage / 'books' / S0
    history = pairs.loc[pairs.entry_date.between(*DEVELOPMENT) & pairs.available_at.lt('2022-01-01')].copy()
    proxy = history.groupby(history.signal_date.dt.to_period('M')).edge.sum()
    paired = {}
    plans = {}
    for code in (E0, E1):
        b = folder / code
        tr = pd.read_parquet(b / 'trades.parquet')
        part = tr.loc[tr.signal_date.between(*DEVELOPMENT) & tr.actual_exit_date.lt('2022-01-01')]
        paired[code] = (part.net_pnl / part.entry_portfolio_nav).groupby(part.signal_date.dt.to_period('M')).sum()
        plan = pd.read_parquet(b / 'plans.parquet').groupby('signal_date').instrument_id.agg(tuple)
        plans[code] = plan
    native = paired[E1].subtract(paired[E0], fill_value=0)
    joined = pd.DataFrame({'proxy': proxy, 'native': native}).fillna(0)
    rho = joined.proxy.corr(joined.native, method='spearman')
    observed = joined.loc[joined.proxy.ne(0) & joined.native.ne(0)]
    agreement = (np.sign(observed.proxy) == np.sign(observed.native)).mean()
    availability = float(pairs.loc[pairs.entry_date.between(*DEVELOPMENT), 'edge'].notna().mean())
    changes = plans[E0].reindex(history.signal_date).fillna('').ne(plans[E1].reindex(history.signal_date).fillna(''))
    compared = history.multiplier.fillna(0).gt(0).to_numpy()
    top_agreement = float((changes.to_numpy()[compared] == history.top2_changed.to_numpy()[compared]).mean())
    oracle_days = history.loc[history.entry_date.between(*PILOT), 'edge']
    oracle_gain = float(oracle_days.clip(lower=0).mean() - max(0, oracle_days.mean()))
    adequate = (len(observed) >= 18 and np.isfinite(rho) and rho >= .50 and agreement >= .60
                and availability >= .70 and top_agreement >= .95
                and float(joined.proxy.sum()) * float(joined.native.sum()) >= 0)
    result = {'proxy_available_fraction': availability, 'nonzero_overlap_months': len(observed),
              'monthly_spearman': float(rho) if np.isfinite(rho) else None,
              'monthly_sign_agreement': float(agreement) if np.isfinite(agreement) else None,
              'top2_change_agreement': top_agreement, 'proxy_development_total': float(joined.proxy.sum()),
              'native_normalized_development_total': float(joined.native.sum()),
              'pilot_oracle_increment_per_opportunity': oracle_gain, 'oracle_floor': ORACLE_FLOOR,
              'oracle_supports_expansion': oracle_gain > ORACLE_FLOOR, 'proxy_pass': bool(adequate)}
    return result, joined.assign(month=joined.index.astype(str)).reset_index(drop=True)


def run(root, workers):
    global _MARKET
    path = root / 'private/matured_pairs.parquet'
    target_file = root / 'private/router_targets.parquet'
    manifest = root / 'matured_pair_manifest.json'
    paths = {'E0': root / 'private/strategies' / E0 / 'pre_risk_fused.parquet',
             'E1': root / 'private/experts' / E1 / 'fused.parquet',
             'market': root / 'data/market.parquet',
             'E0_risk': root / 'private/strategies' / E0 / 'daily_risk.parquet'}
    identity = digest([[(k, sha256_file(p)) for k, p in paths.items()], sha256_file(Path(__file__)),
                       BUDGET, HORIZON, ASOF.isoformat()])
    if manifest.is_file() and path.is_file() and target_file.is_file():
        memo = read(manifest)
        if (memo['identity'] == identity and memo['pairs_sha256'] == sha256_file(path)
                and memo['targets_sha256'] == sha256_file(target_file)):
            return memo
    _MARKET = setup(root)
    a, left = _daily_top(paths['E0'])
    b, right = _daily_top(paths['E1'])
    risk = pd.read_parquet(paths['E0_risk']).set_index('signal_date').allocation_multiplier
    tasks = [(d, entry, risk.get(d, np.nan), left.get(d, a.iloc[:0]).head(2), right.get(d, b.iloc[:0]).head(2))
             for d, entry in zip(_MARKET.calendar[:-1], _MARKET.calendar[1:], strict=True)
             if pd.Timestamp(DEVELOPMENT[0]) <= entry <= ASOF]
    with ProcessPoolExecutor(min(workers, 16), mp_context=get_context('fork')) as pool:
        table = pd.DataFrame(pool.map(_one, tasks, chunksize=10))
    # A standalone account cannot open from a signal before its first session.
    for bounds in STAGES.values():
        first = table.loc[table.entry_date.between(*bounds), 'entry_date'].min()
        reset = table.entry_date.eq(first) & table.signal_date.lt(bounds[0])
        if reset.any():
            for code in ('e0', 'e1'):
                table.loc[reset, f'{code}_status'] = 'OUTSIDE_PHASE_INITIAL_CASH'
                table.loc[reset, f'{code}_pnl'] = 0.0
                table.loc[reset, f'{code}_fills'] = 0
                table.loc[reset, f'{code}_rejects'] = 0
                for idx in table.index[reset]:
                    table.at[idx, f'{code}_closed'] = []
                table.loc[reset, f'{code}_available_at'] = first + CLOSE
            table.loc[reset, 'edge'] = 0.0
            table.loc[reset, 'available_at'] = first + CLOSE
            table.loc[reset, 'top2_changed'] = False
    targets = future_target(table, HORIZON)
    write_parquet(path, table)
    write_parquet(target_file, targets)
    result, months = _static_reconciliation(root, table)
    months.to_csv(root / 'proxy_native_by_month.csv', index=False)
    memo = {'identity': identity, 'pairs': len(table), 'matured_pairs': int(table.edge.notna().sum()),
            'matured_targets': int(targets.target.notna().sum()), 'horizon': HORIZON, 'reference_cny': BUDGET,
            'status_counts': {col: table[col].value_counts().to_dict() for col in ('e0_status', 'e1_status')},
            'pairs_sha256': sha256_file(path), 'targets_sha256': sha256_file(target_file), 'reconciliation': result}
    write_json(manifest, memo)
    print('Shadow opportunities', memo['matured_pairs'], 'of', memo['pairs'], 'proxy pass', result['proxy_pass'], flush=True)
    return memo
