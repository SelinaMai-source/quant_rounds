"""Reproduce the baseline and the single-input expert bank with native R7 books."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context

import pandas as pd

from coalpha.state import freeze
from core.round27.io import write_json, write_parquet, write_text
from core.round30_r7_v1 import accounts as native
from core.round30_r7_v1.baseline import SIG, apply_state, fuse, read, scale
from core.round30_r7_v1.contract import COSTS, digest
from core.round34_r7_v1 import accounts, baseline
from core.round7.risk import auction_and_style
from core.stock_readonly import sha256_file

from .contract import E0, E1, HEADS, S0, STAGES, EXTENSION, PARENT, FRAMEWORK, PUBLIC_ARCHIVE, LOCAL_ARCHIVE, ablations


def inputs(original, root):
    baseline.require_parity(original)
    linked = ['data', 'private/scopes', f'private/strategies/{E0}', 'audit/inherited_data.json',
              'audit/preregistration.json', 'audit/baseline_signal_manifest.json']
    for name in linked:
        source, target = original / name, root / name
        if not source.exists():
            raise FileNotFoundError(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_symlink() and not target.exists():
            target.symlink_to(source.resolve(), target_is_directory=source.is_dir())
        if target.resolve() != source.resolve():
            raise ValueError(f'Baseline input points to the wrong archive: {name}')
    inherited = read(original / 'audit/inherited_data.json')
    for name, expected in inherited['materialized'].items():
        if name.startswith('data/'):
            baseline.verify_hash(root / name, expected)
    for name, expected in inherited['baseline_scopes'].items():
        baseline.verify_hash(root / 'private/scopes' / name, expected)
    identity = read(original / 'baseline_identity.json')
    freeze(root / 'baseline_identity.json', identity | {
        'round35_parent': PARENT, 'framework_parent': FRAMEWORK, 'public_archive': PUBLIC_ARCHIVE,
        'local_archive': LOCAL_ARCHIVE, 'source_data_version': inherited['data_version'],
    })
    return inherited


def _fit(repo, root, job):
    code, head, field = job
    directory = root / 'private/experts' / code
    output = directory / 'head.parquet'
    memo = directory / 'training.json'
    features = [f for f in head.features if f != field]
    if output.is_file() and memo.is_file():
        previous = read(memo)
        frozen_data = read(root / 'audit/inherited_data.json')['data_version']
        if (previous['features'] == features and previous['data'] == frozen_data
                and sha256_file(output) == previous['head_sha256']
                and all((root / row['path']).is_file()
                        and sha256_file(root / row['path']) == row['model_sha256'] for row in previous['models'])):
            return code, head.name, previous['head_sha256']
    predictions, models = accounts.refit_head(repo, root, head, features, {}, code, 2018, 2026,
                                               evaluation_labels=False)
    for row in models:
        year, seed = row['year'], row['seed']
        row['path'] = f'private/r34_models/{head.name}/{code}/{year}/{seed}/models/xgbranker_{year-3}_{year-1}_to_{year}.json'
    write_parquet(output, predictions)
    receipt = {'features': features, 'removed': field, 'models': models, 'head_sha256': sha256_file(output),
               'data': read(root / 'audit/inherited_data.json')['data_version']}
    write_json(memo, receipt)
    return code, head.name, receipt['head_sha256']


def setup(root):
    if native.MARKET is None:
        native.setup_market(root, read(root / 'audit/inherited_data.json'))
    return native.MARKET


def expert_plans(repo, root, workers):
    base = root / 'private/strategies' / E0
    original = {head.name: pd.read_parquet(root / f'private/scopes/{head.name}_base.parquet') for head in HEADS}
    panel = pd.read_parquet(root / 'data/risk_panel.parquet')
    risk = pd.read_parquet(base / 'daily_risk.parquet')
    identity = read(root / 'audit/baseline_signal_manifest.json')
    plans = {E0: (pd.read_parquet(base / 'signals.parquet'), identity)}
    with ProcessPoolExecutor(workers, mp_context=get_context('fork')) as pool:
        for code, head, score_hash in pool.map(partial(_fit, repo, root), ablations()):
            path = root / 'private/experts' / code
            heads = original | {head: pd.read_parquet(path / 'head.parquet')}
            fused = fuse(heads['five'], heads['ten'], panel[SIG + ['d1_open_gap']])
            write_parquet(path / 'fused.parquet', fused)
            plans[code] = (apply_state(fused, risk), identity | {'model_identity': digest([code, score_hash])})
            print('trained', code, flush=True)
    return plans


def run_books(root, stages, plans, fees, workers, resume):
    setup(root)
    native.ROOT, native.RESUME = root, resume
    native.SIGNALS.update({code: value[0] for code, value in plans.items()})
    native.IDENTITIES.update({code: value[1] for code, value in plans.items()})
    tasks = [(stage, fee, code) for stage, codes in fees.items() for fee, variants in codes.items() for code in variants]
    previous = native.STAGES
    native.STAGES = previous | stages
    try:
        with ProcessPoolExecutor(min(workers, len(tasks)), mp_context=get_context('fork')) as pool:
            list(pool.map(partial(native._book, baseline=E0), tasks))
    finally:
        native.STAGES = previous


def replay_baseline(original, root, workers, resume):
    src = root / 'private/strategies' / E0
    signals = pd.read_parquet(src / 'signals.parquet')
    identity = read(root / 'audit/baseline_signal_manifest.json')
    panel = pd.read_parquet(root / 'data/risk_panel.parquet')
    context = pd.read_parquet(root / 'data/context.parquet')
    pre = pd.read_parquet(src / 'pre_risk_fused.parquet')
    recreated, risk, _ = scale(pre, context, auction_and_style(panel))
    pd.testing.assert_frame_equal(recreated, signals, check_exact=True)
    pd.testing.assert_frame_equal(risk, pd.read_parquet(src / 'daily_risk.parquet'), check_exact=True)
    stages = {name: {fee: (E0,) for fee in COSTS} for name in STAGES}
    run_books(root, STAGES, {E0: (signals, identity)}, stages, workers, resume)
    proof = {}
    for stage in STAGES:
        for fee in COSTS:
            shelf = f'{stage}/books/{fee}/{E0}'
            source, current = original / shelf, root / shelf
            saved, made = (read(x / 'summary.json') for x in (source, current))
            for name, receipt in saved['books'].items():
                baseline.verify_hash(source / name, receipt['sha256'])
                pd.testing.assert_frame_equal(pd.read_parquet(source / name), pd.read_parquet(current / name),
                                              check_exact=True)
            assert saved['terminal_nav'] == made['terminal_nav']
            proof[f'{stage}/{fee}'] = {'status': 'EXACT', 'ledgers': sorted(saved['books']),
                                       'nav_sha256': made['books']['nav.parquet']['sha256']}
    write_json(root / 'audit/e0_parity.json', proof)
    return proof


def run_ablations(repo, root, workers, resume):
    plans = expert_plans(repo, root, workers)
    annual = {f'year_{year}': (f'{year}-01-01', f'{year}-12-31' if year < 2026 else EXTENSION[1])
              for year in range(2018, 2027)}
    # The final phase is already an independent 2026 cash account.
    independent = annual.copy()
    independent.pop('year_2026')
    stages = STAGES | independent
    fees = {stage: {S0: tuple(plans)} for stage in stages}
    for stage in STAGES:
        fees[stage].update({fee: (E1,) for fee in COSTS if fee != S0})
    run_books(root, stages, plans, fees, workers, resume)
    report_ablations(root, stages)
    write_json(root / 'audit/ablations_complete.json', {'variants': len(plans) - 1, 'stages': stages})


def report_ablations(root, stages):
    records, attribution = [], []
    for stage, (first, last) in stages.items():
        folder = root / stage / 'books' / S0
        base_nav = pd.read_parquet(folder / E0 / 'nav.parquet')
        for code, head, field in ablations():
            nav = pd.read_parquet(folder / code / 'nav.parquet')
            pd.testing.assert_series_equal(base_nav.trade_date, nav.trade_date, check_exact=True)
            bins = [('ACCOUNT', f'{first}/{last}', first, last)] if stage in STAGES else [
                ('YEAR_CASH_RESET', first[:4], first, last)]
            if stage in STAGES:
                if first == EXTENSION[0]:
                    bins.append(('YEAR_CASH_RESET', '2026', first, last))
                for freq, label in [('Y', 'YEAR_CONTINUOUS'), ('M', 'MONTH_CONTINUOUS')]:
                    bins.extend((label, str(period), part.trade_date.min(), part.trade_date.max())
                                for period, part in nav.groupby(nav.trade_date.dt.to_period(freq)))
                pair = accounts.summarize(root, stage, code, S0)
                a = pair['attribution']
                assert abs(a['reconciliation_residual_cny']) < 1e-5
                attribution.append({'stage': stage, 'head': head.name, 'field': field,
                                    'drop_minus_e0_cny': pair['wealth_delta'], **a})
            for kind, period, start, end in bins:
                a, b = (accounts._span(table, start, end) for table in (base_nav, nav))
                records.append({'stage': stage, 'type': kind, 'period': period,
                                'head': head.name, 'field': field, 'fee': S0,
                                'e0_return': a['return'], 'drop_return': b['return'],
                                'retention_return': a['return'] - b['return'], 'drop_minus_e0': b['return'] - a['return'],
                                'retention_cny': (a['terminal_nav'] - a['starting_nav']) - (b['terminal_nav'] - b['starting_nav']),
                                'e0_ending_nav': a['terminal_nav'], 'drop_ending_nav': b['terminal_nav'],
                                'e0_drawdown': a['max_drawdown'], 'drop_drawdown': b['max_drawdown']})
    write_text(root / 'factor_head_ablation_returns.csv', pd.DataFrame(records).to_csv(index=False))
    write_json(root / 'audit/ablation_attribution.json', attribution)
