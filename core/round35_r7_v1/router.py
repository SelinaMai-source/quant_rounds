"""Point-in-time monthly router and comparable execution studies."""
import numpy as np
import pandas as pd

from coalpha.routing import fit_gate
from core.round27.io import write_json, write_text
from core.round30_r7_v1.baseline import apply_state, read, scale
from core.round30_r7_v1.contract import COSTS, digest
from core.round34_r7_v1 import accounts
from core.round7.risk import auction_and_style
from core.stock_readonly import sha256_file

from .contract import (ALPHA, BLOCK, DRAWS, EDGE_FLOOR, E0, E1, EXTENSION, FREQUENCIES,
                       PILOT, REVIEW, S0, SEED, SELECTION, STAGES, ablations)
from .experts import run_books

FREQUENCY_PERIODS = {'weekly': 'W-SUN', 'monthly': 'M'}


def switches(dates, frequency):
    dates = pd.DatetimeIndex(dates)
    if not dates.is_unique or not dates.is_monotonic_increasing or frequency not in FREQUENCIES:
        raise ValueError('Expected a sorted exchange calendar and a declared frequency')
    if frequency in FREQUENCY_PERIODS:
        groups = dates.to_period(FREQUENCY_PERIODS[frequency])
    else:
        span = {'bimonthly': 2, 'quarterly': 3, 'semiannual': 6}[frequency]
        groups = dates.year * 12 + (dates.month - 1) // span * span
    return ~groups.duplicated()


def splice(experts, selected_dates):
    left, right = experts[E0], experts[E1]
    alpha = pd.concat([left.loc[~left.signal_date.isin(selected_dates)],
                       right.loc[right.signal_date.isin(selected_dates)]], ignore_index=True)
    return alpha.sort_values(['signal_date', 'score', 'instrument_id'],
                             ascending=[True, False, True]).reset_index(drop=True)


def decide(state, feature, targets, frequency, first_live, *, identity, expert_training, edge_floor=EDGE_FLOOR):
    data = state[['date', 'signal_date', 'available_at']].merge(feature[['date', 'value']], on='date',
                                                                 how='left', validate='one_to_one')
    training = data.merge(targets, on='date', how='left', validate='one_to_one')
    dates = pd.DatetimeIndex(data.date)
    first_live = pd.Timestamp(first_live)
    if not (data.available_at < data.date).all():
        raise ValueError('A state observation is too late for its routed entry')
    gates = {year: fit_gate(training, pd.Timestamp(year, 1, 1)) for year in sorted(set(dates.year))}
    selected = E0
    last = {}
    rows = []
    for row, scheduled in zip(data.itertuples(index=False), switches(dates, frequency), strict=True):
        previous = selected
        if row.date >= first_live and scheduled:
            gate = gates[row.date.year]
            cutoff = pd.Timestamp(row.date.year, 1, 1)
            if gate is None:
                selected, reason = E0, 'INSUFFICIENT_TRAINING'
            elif not np.isfinite(row.value):
                selected, reason = E0, 'STATE_UNAVAILABLE'
            elif gate.choose_b(row.value, edge_floor):
                selected, reason = E1, 'EXPECTED_EDGE'
            else:
                selected = E0
                reason = ('EDGE_GATE_BLOCKED' if row.value * gate.direction >= gate.threshold
                          else 'STATE_NOT_TRIGGERED')
            last = {'last_decision_date': row.date, 'state_available_at': row.available_at,
                    'state_value': row.value, 'train_cutoff': cutoff,
                    'direction': gate.direction if gate else np.nan,
                    'threshold': gate.threshold if gate else np.nan,
                    'expected_edge': gate.expected_edge if gate else np.nan,
                    'state_hit': bool(gate and np.isfinite(row.value) and row.value * gate.direction >= gate.threshold),
                    'label_end_time': gate.label_end_time if gate else None, 'decision_reason': reason}
        model_end = expert_training[selected].get(str(row.signal_date.year), '')
        rows.append({'entry_date': row.date, 'signal_date': row.signal_date,
                     'decision_time': row.date + pd.Timedelta(hours=9, minutes=15),
                     'available_at': last.get('state_available_at'), 'scheduled': bool(scheduled),
                     'frequency': frequency, 'expert_id': selected, 'source_hash': identity,
                     'previous_expert': previous, 'actual_switch': previous != selected, 'edge_floor': edge_floor,
                     'model_train_end': model_end,
                     **(last or {'decision_reason': 'DEVELOPMENT_E0'})})
    return pd.DataFrame(rows)


class Replay:
    def __init__(self, root, state, targets, workers, resume):
        self.root, self.state, self.targets, self.workers, self.resume = root, state, targets, workers, resume
        archive = root / 'private/strategies' / E0
        paths = (archive / 'pre_risk_fused.parquet', root / 'private/experts' / E1 / 'fused.parquet')
        self.experts = {code: pd.read_parquet(path) for code, path in zip((E0, E1), paths, strict=True)}
        self.fixed_risk = pd.read_parquet(archive / 'daily_risk.parquet')
        self.context = pd.read_parquet(root / 'data/context.parquet')
        self.shared = auction_and_style(pd.read_parquet(root / 'data/risk_panel.parquet'))
        model = read(root / 'private/experts' / E1 / 'training.json')
        maturity = {str(row['year']): row['train_maturity'] for row in model['models']}
        e0_maturity = {}
        for stage in ('five', 'ten'):
            source = pd.read_parquet(root / f'data/{stage}_train.parquet')
            from .contract import HEADS
            from core.round30_r7_v1.baseline import fit_panel
            head = next(h for h in HEADS if h.name == stage)
            for year in range(2018, 2027):
                value = str(fit_panel(head, source, year)[head.label_end_column].max().date())
                e0_maturity[str(year)] = max(e0_maturity.get(str(year), ''), value)
                if stage == 'ten':
                    maturity[str(year)] = max(maturity[str(year)], value)
        self.maturity = {E0: e0_maturity, E1: maturity}
        self.identity = {code: sha256_file(path) for code, path in zip((E0, E1), paths, strict=True)}
        from core.round28.train import frame_digest
        self.input_hash = frame_digest(state)
        self.signal_meta = read(root / 'audit/baseline_signal_manifest.json')
        for code, dates in ((E0, []), (E1, self.experts[E1].signal_date.unique())):
            expected = self.experts[code].reset_index(drop=True)
            pd.testing.assert_frame_equal(splice(self.experts, dates), expected, check_exact=True)

    def _risk(self, alpha, risk):
        if risk == 'fixed':
            return apply_state(alpha, self.fixed_risk)
        return scale(alpha, self.context, self.shared)[0]

    def static(self, code, risk):
        return self._risk(self.experts[code], risk), self.signal_meta | {
            'model_identity': digest([self.identity[code], risk]), 'risk_path': risk}

    def routed(self, state_id, feature, frequency, first_live, risk, *, edge_floor=EDGE_FLOOR):
        fingerprint = digest([state_id, self.input_hash, self.identity])
        daily = decide(self.state, feature, self.targets, frequency, first_live,
                      identity=fingerprint, expert_training=self.maturity, edge_floor=edge_floor)
        selected = daily.loc[daily.expert_id.eq(E1), 'signal_date']
        alpha = splice(self.experts, selected)
        return (self._risk(alpha, risk), self.signal_meta | {
            'model_identity': digest([fingerprint, frequency, risk, edge_floor]), 'risk_path': risk}), daily

    def books(self, stages, plans, fees=(S0,)):
        matrix = {name: {fee: tuple(plans) for fee in fees} for name in stages}
        run_books(self.root, stages, plans, matrix, self.workers, self.resume)


def _path(root, stage, code, fee):
    return root / stage / 'books' / fee / code


def results(root, stage, code, fee=S0):
    return read(_path(root, stage, code, fee) / 'summary.json')


def experiment_id(state_id, freq, risk):
    return f'{state_id}__{freq}__{risk}'


def controls(replay, configs, first_live, risk):
    plans = {f'{expert}__{risk}': replay.static(expert, risk) for expert in (E0, E1)}
    logs = {}
    for key, values in configs.items():
        code = experiment_id(key, 'monthly', risk)
        plans[code], logs[code] = replay.routed(key, values, 'monthly', first_live, risk)
    return plans, logs


def screen(replay, features, common, *, development):
    stage, bounds = ('pilot_2020_2021', PILOT) if development else ('selection_2022_2023', SELECTION)
    plans, decisions = controls(replay, common, bounds[0], 'fixed')
    for key, values in features.items():
        frequencies = ('monthly',) if development else FREQUENCIES
        for frequency in frequencies:
            code = experiment_id(key, frequency, 'fixed')
            plans[code], decisions[code] = replay.routed(key, values, frequency, bounds[0], 'fixed')
    replay.books({stage: bounds}, plans)
    terminal = {code: results(replay.root, stage, code)['terminal_nav'] for code in plans}
    bar = max(terminal[code] for code in terminal if
              code in [f'{E0}__fixed', f'{E1}__fixed'] or code.startswith('control_'))
    logs = pd.concat((daily.loc[daily.entry_date.between(*bounds)].assign(variant=code)
                      for code, daily in decisions.items()), ignore_index=True)
    write_text(replay.root / f'{stage}_decisions.csv', logs.to_csv(index=False))
    selected = logs.groupby('variant').expert_id.agg(lambda expert: int(expert.eq(E1).sum()))
    rows = [{'stage': stage, 'code': code, 'nav': wealth, 'threshold_nav': bar, 'delta_vs_controls': wealth - bar,
             'e1_dates': int(selected.get(code, 0))}
            for code, wealth in terminal.items()]
    passed = {key: terminal[experiment_id(key, 'monthly', 'fixed')] - bar for key in features
              if terminal[experiment_id(key, 'monthly', 'fixed')] > bar}
    return passed, rows


def _block(values):
    v = np.asarray(values, dtype=float)
    if len(v) < 2 * BLOCK or not np.isfinite(v).all():
        return np.nan, np.nan, 1.
    rng = np.random.default_rng(SEED)
    starting = rng.integers(0, len(v) - BLOCK + 1, size=(DRAWS, int(np.ceil(len(v) / BLOCK))))
    sample = (starting[..., None] + np.arange(BLOCK)).reshape(DRAWS, -1)[:, :len(v)]
    d = np.mean(v[sample], axis=1)
    low, high = np.quantile(d, (.025, .975))
    p = (1 + np.sum(d - v.mean() >= v.mean())) / (DRAWS + 1)
    return float(low), float(high), float(p)


def _holm(p_values):
    out = np.zeros(len(p_values))
    order = np.argsort(p_values, kind='stable')
    out[order] = np.minimum(1, np.maximum.accumulate(np.asarray(p_values)[order] * np.arange(len(out), 0, -1)))
    return out


def _native_pair(root, stage, code, comparator, fee, bounds):
    p, q = (_path(root, stage, x, fee) for x in (code, comparator))
    a, b = (pd.read_parquet(z / 'nav.parquet') for z in (p, q))
    pd.testing.assert_series_equal(a.trade_date, b.trade_date, check_exact=True)
    selected = a.trade_date.between(*bounds)
    left, right = (accounts._span(v, *bounds) for v in (a, b))
    diff = a.loc[selected, 'daily_return'] - b.loc[selected, 'daily_return']
    ci_low, ci_high, p_value = _block(diff) if fee == S0 else (np.nan, np.nan, np.nan)
    monthly = diff.groupby(a.loc[selected, 'trade_date'].dt.to_period('M')).sum()
    positive = monthly.loc[monthly.gt(0)]
    changed = []
    for part in (p, q):
        orders = pd.read_parquet(part / 'orders.parquet')
        traded = orders.loc[orders.side.eq('buy') & orders.status.eq('FILLED') & orders.execution_date.between(*bounds)]
        changed.append(traded.groupby('execution_date').instrument_id.agg(lambda x: tuple(sorted(x))))
    impact = changed[0].reindex(changed[0].index.union(changed[1].index)).fillna('').ne(
        changed[1].reindex(changed[0].index.union(changed[1].index)).fillna('')).sum()
    exposure = a.loc[selected, 'market_value'].div(a.loc[selected, 'total_asset'])
    return {'stage': stage, 'code': code, 'comparator': comparator, 'fee': fee, 'start': bounds[0], 'end': bounds[1],
            'wealth_lift': (1 + left['return']) / (1 + right['return']) - 1, 'return': left['return'],
            'comparator_return': right['return'], 'ending_nav': left['terminal_nav'],
            'comparator_ending_nav': right['terminal_nav'], 'max_drawdown': left['max_drawdown'],
            'sharpe': left['sharpe'], 'average_exposure': exposure.mean(), 'peak_exposure': exposure.max(),
            'ci_low_daily': ci_low, 'ci_high_daily': ci_high, 'p_value': p_value, 'changed_fill_days': int(impact),
            'largest_positive_month_share': positive.max() / positive.sum() if len(positive) else np.nan}


def diagnostic_effects(root, dates):
    paired = pd.read_parquet(root / 'private/matured_pairs.parquet')
    state = dates[['date', 'recent_edge', 'opening_spread', 'post_entry_spread',
                   'outside_reference_fraction', 'normalized_location_shift']].rename(columns={'date': 'entry_date'})
    daily = paired.merge(state, on='entry_date', validate='one_to_one')
    for f in ('recent_edge', 'opening_spread', 'post_entry_spread', 'outside_reference_fraction', 'normalized_location_shift'):
        split = daily.loc[daily.entry_date.lt('2022-01-01'), f].median()
        daily[f + '_bucket'] = np.select([daily[f].isna(), daily[f].ge(split)], ['UNKNOWN', 'HIGH'], default='LOW')
    reports = []
    for key in [x for x in daily if x.endswith('_bucket')]:
        for (year, state), subset in daily.groupby([daily.entry_date.dt.year, key]):
            records = {'status': state, 'state_variable': key.removesuffix('_bucket'), 'year': year,
                       'head': 'five', 'field': 'h4_large_net_to_turnover', 'entries': len(subset),
                       'matured_entries': subset.edge.notna().sum(), 'retention_edge': -subset.edge.mean()}
            reports.append(records)
    write_text(root / 'expert_state_effects.csv', pd.DataFrame(reports).to_csv(index=False))
    groups = [col for col in daily if col.endswith('_bucket')]
    records = []
    for stage, bounds in STAGES.items():
        data = daily.loc[daily.entry_date.between(*bounds), ['entry_date', *groups]].copy()
        base = cohort_returns(root, stage, E0)
        data = data.join(base.rename('base'), on='entry_date')
        open_base = terminal_entries(root, stage, E0)
        for code, head, field in ablations():
            paired = data.join(cohort_returns(root, stage, code).rename('drop'), on='entry_date')
            pending = paired.entry_date.isin(open_base.union(terminal_entries(root, stage, code)))
            known_returns = paired[['base', 'drop']].fillna(0)
            paired['retention'] = (known_returns.base - known_returns['drop']).where(~pending)
            for variable in groups:
                for (year, key), subset in paired.groupby([paired.entry_date.dt.year, variable]):
                    monthly = subset.groupby(subset.entry_date.dt.to_period('M')).retention.mean().dropna()
                    records.append({'head': head.name, 'field': field, 'year': int(year),
                                    'state_variable': variable.removesuffix('_bucket'), 'state': key,
                                    'days': len(subset), 'matured_days': subset.retention.notna().sum(),
                                    'economic_days': subset.retention.dropna().ne(0).sum(),
                                    'retention_cohort_return': subset.retention.mean(),
                                    'worst_month': str(monthly.idxmin()) if len(monthly) else None,
                                    'worst_month_retention': monthly.min(),
                                    'best_month': str(monthly.idxmax()) if len(monthly) else None,
                                    'best_month_retention': monthly.max()})
    write_text(root / 'factor_state_ablation.csv', pd.DataFrame(records).to_csv(index=False))


def cohort_returns(root, stage, code):
    book = _path(root, stage, code, S0)
    trades = pd.read_parquet(book / 'trades.parquet', columns=['entry_date', 'net_pnl', 'entry_portfolio_nav'])
    if trades.entry_portfolio_nav.le(0).any():
        raise ValueError('Entry portfolio NAV must be positive')
    return trades.net_pnl.div(trades.entry_portfolio_nav).groupby(trades.entry_date).sum()


def terminal_entries(root, stage, code):
    book = _path(root, stage, code, S0)
    return pd.DatetimeIndex(pd.read_parquet(book / 'terminal.parquet', columns=['entry_date']).entry_date.unique())


def compare(replay, finalists, features, common, development_choice):
    stage_start = SELECTION[0]
    plans, logs = {}, {}
    for risk in ('fixed', 'top2'):
        p, log = controls(replay, common, stage_start, risk)
        plans.update(p)
        logs.update(log)
        for freq in (x for x in FREQUENCIES if x != 'monthly'):
            control = 'control_recent_edge'
            code = experiment_id(control, freq, risk)
            plans[code], logs[code] = replay.routed(control, common[control], freq, stage_start, risk)
        for state_id in finalists:
            for freq in FREQUENCIES:
                code = experiment_id(state_id, freq, risk)
                plans[code], logs[code] = replay.routed(state_id, features[state_id], freq, stage_start, risk)
    replay.books(STAGES, plans, tuple(COSTS))
    if logs:
        output = pd.concat((frame.assign(variant=code) for code, frame in logs.items()), ignore_index=True)
        write_text(replay.root / 'router_decisions.csv', output.to_csv(index=False))
    rows = []
    for code, decisions in logs.items():
        risk = code.rsplit('__', 1)[1]
        for stage, bounds in zip(STAGES, (REVIEW, EXTENSION), strict=True):
            relevant = decisions.loc[decisions.entry_date.between(*bounds)]
            switches_count = int(relevant.expert_id.ne(relevant.expert_id.shift()).sum() - bool(len(relevant)))
            for fee in COSTS:
                expense = results(replay.root, stage, code, fee)
                for expert in (E0, E1):
                    rows.append(_native_pair(replay.root, stage, code, f'{expert}__{risk}', fee, bounds) | {
                        'switches': switches_count, 'e1_dates': int(relevant.expert_id.eq(E1).sum()),
                        'account_turnover': expense['turnover'], 'account_trading_cost': expense['trading_costs'],
                        'account_rejected_orders': expense['rejected_orders']})
    report = pd.DataFrame(rows)
    selected = report.fee.eq(S0) if len(report) else pd.Series(dtype=bool)
    if len(report):
        report.loc[selected, 'holm_p'] = _holm(report.loc[selected, 'p_value'].to_numpy())
    report['development_static_expert'] = development_choice
    write_text(replay.root / 'frequency_comparison.csv', report.to_csv(index=False))
    attribution = []
    for code in logs:
        risk = code.rsplit('__', 1)[1]
        for stage in STAGES:
            for control in (E0, E1):
                pair = accounts.summarize(replay.root, stage, code, S0, comparator=f'{control}__{risk}')
                assert abs(pair['attribution']['reconciliation_residual_cny']) < 1e-5
                attribution.append({'code': code, 'stage': stage, 'comparator': control, **pair['attribution']})
    write_json(replay.root / 'audit/router_attribution.json', attribution)
    status = 'NO_FROZEN_ROUTER'
    if finalists:
        key = next(iter(finalists))
        primary = report.loc[report.code.eq(experiment_id(key, 'monthly', 'top2'))]
        both_risks = report.loc[report.code.isin([experiment_id(key, 'monthly', x) for x in ('top2', 'fixed')])]
        main = primary.loc[primary.fee.eq(S0)]
        pragmatic = both_risks.wealth_lift.gt(0).all() and primary.changed_fill_days.ge(20).all()
        supported = (main.holm_p.lt(ALPHA).all() and main.ci_low_daily.gt(0).all()
                     and main.largest_positive_month_share.le(.5).all())
        status = 'FORWARD_SHADOW_CANDIDATE' if pragmatic and supported else 'INSUFFICIENT_EVIDENCE' if pragmatic else 'REJECT'
    write_json(replay.root / 'audit/router_verdict.json', {'status': status, 'frozen': list(finalists),
              'tested_comparisons': int(selected.sum()), 'rows': len(report), 'fees': list(COSTS)})
    return status
