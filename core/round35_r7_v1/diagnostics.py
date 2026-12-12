"""Diagnostics for the unchanged candidate masks and native books."""
from datetime import date

import numpy as np
import pandas as pd

from core.round27.io import write_json, write_parquet, write_text
from core.round28.data import _range, sources
from core.round30_r7_v1.baseline import KEYS, SIG, fit_panel
from core.round34_r7_v1.core_factors import _daily
from core.round7.contract import GAP_FLOOR

from .contract import E0, EXTENSION, HEADS, S0, STAGES

LAST = pd.Timestamp(EXTENSION[1])
CLOSE = pd.Timedelta(hours=16)
ACTIVE = ('SCORED', 'BUY_ELIGIBLE', 'TOP2', 'FILLED')


def _from_books(root, name):
    pieces = [pd.read_parquet(root / stage / 'books' / S0 / E0 / name) for stage in STAGES]
    return pd.concat(pieces, ignore_index=True)


def memberships(root, panel):
    opens = pd.read_parquet(root / 'data/opening_quotes.parquet')
    panel = panel.merge(opens[KEYS + ['entry_date', 'known_gap', 'open_reason']], on=KEYS, validate='one_to_one')
    panel['eligible'] = panel.known_gap.ge(GAP_FLOOR) & panel.open_reason.eq('ok')
    selected = _from_books(root, 'plans.parquet')[SIG].drop_duplicates().rename(columns={'signal_date': 'trade_date'})
    orders = _from_books(root, 'orders.parquet')
    filled = orders.loc[orders.status.eq('FILLED') & orders.side.eq('buy'), SIG].drop_duplicates()
    filled = filled.rename(columns={'signal_date': 'trade_date'})
    keys = pd.MultiIndex.from_frame(panel[KEYS])
    panel['top2'] = keys.isin(pd.MultiIndex.from_frame(selected))
    panel['filled'] = keys.isin(pd.MultiIndex.from_frame(filled))
    return panel


def board_regime(keys):
    code = keys.instrument_id.str.split('.').str[0]
    return np.select(
        [code.str.startswith(('300', '301')) & keys.trade_date.lt('2020-08-24'),
         code.str.startswith(('300', '301')), code.str.startswith('688'),
         keys.instrument_id.str.endswith('.XBEI')],
        ['CHINEXT_BEFORE_20200824', 'CHINEXT_AFTER_20200824', 'STAR', 'BEIJING'], default='MAIN',
    )


def _market(root):
    path = root / 'private/market_context_daily.parquet'
    if path.is_file():
        return pd.read_parquet(path)
    fields = ['trade_date', 'close', 'pre_close', 'volume', 'paused']
    quotes = pd.read_parquet(root / 'data/market.parquet', columns=fields)
    live = quotes.loc[~quotes.paused.fillna(True) & quotes.pre_close.gt(0) & quotes.close.gt(0)].copy()
    live['market_return'] = live.close / live.pre_close - 1
    live['amount_proxy_cny'] = live.close * live.volume
    daily = live.groupby('trade_date', as_index=False).agg(
        market_return=('market_return', 'mean'), market_dispersion=('market_return', 'std'),
        market_volume=('volume', 'sum'), amount_proxy_cny=('amount_proxy_cny', 'sum'), stocks=('close', 'size'))
    context = pd.read_parquet(root / 'data/context.parquet')
    daily = daily.merge(context, on='trade_date', how='left', validate='one_to_one')
    daily['trend20'] = (1 + daily.market_return).rolling(20, min_periods=20).apply(np.prod, raw=True) - 1
    daily['volatility20'] = daily.market_return.rolling(20, min_periods=20).std()
    daily['ecology20'] = daily.prev_limit_relimit_rate.rolling(20, min_periods=20).mean()
    daily['breadth_state'] = np.where(daily.market_up_ratio.ge(.45), 'BREADTH_PASS', 'BREADTH_LOW')
    daily.loc[daily.market_up_ratio.isna(), 'breadth_state'] = 'UNKNOWN'
    write_parquet(path, daily)
    return daily


def _directions(root, head):
    train = pd.read_parquet(root / f'data/{head.name}_train.parquet')
    result = {}
    for year in range(2018, 2027):
        prior = fit_panel(head, train, year)
        means = {field: _daily(prior, field, head.target).rank_ic.mean() for field in head.features}
        result[year] = {field: (1 if v > 0 else -1 if v < 0 else np.nan) for field, v in means.items()}
    return pd.DataFrame.from_dict(result, orient='index')


def _stat_rows(panel, head, directions, mask_id, frequency=None, state_key=None):
    tag = panel.trade_date.dt.to_period(frequency).astype(str) if frequency else panel[state_key]
    mature = panel[head.label_end_column].le(LAST) & panel[head.target].notna()
    active = panel.loc[mature]
    rows = []
    for field in head.features:
        dated = _daily(active, field, head.target).rename(columns={'date': 'trade_date'})
        dated['direction'] = dated.trade_date.dt.year.map(directions[field])
        dated['signed_rank_ic'] = dated.rank_ic * dated.direction
        dated['period'] = dated.trade_date.dt.to_period(frequency).astype(str) if frequency else dated.trade_date.map(
            panel.drop_duplicates('trade_date').set_index('trade_date')[state_key])
        for key, subset in panel.groupby(tag, sort=True):
            valid = subset.loc[mature.loc[subset.index] & subset[field].notna()]
            if state_key in ('board_regime', 'liquidity'):
                pair = _daily(valid, field, head.target).rename(columns={'date': 'trade_date'})
                pair['signed_rank_ic'] = pair.rank_ic * pair.trade_date.dt.year.map(directions[field])
            else:
                pair = dated.loc[dated.period.eq(key)]
            rows.append({
                'head': head.name, 'field': field, 'sample': mask_id, 'period': str(key),
                'context': state_key or frequency, 'rows': len(subset), 'valid_field_rows': int(subset[field].notna().sum()),
                'coverage': float(subset[field].notna().mean()),
                'matured_rows': int(mature.loc[subset.index].sum()), 'paired_rows': len(valid),
                'ic_days': len(pair), 'raw_rank_ic': pair.rank_ic.mean(),
                'train_directed_rank_ic': pair.signed_rank_ic.mean(),
                'upper_minus_lower_net': pair.upper_minus_lower.mean(), 'outcome_q05': valid[head.target].quantile(.05),
                'loss_share': valid[head.target].lt(0).mean(),
            })
    return rows


def _head(root, head, daily, liquidity):
    frame = pd.read_parquet(root / f'data/{head.name}_candidates.parquet')
    eligible = pd.read_parquet(root / f'private/scopes/{head.name}_base.parquet', columns=SIG)
    eligible = eligible.rename(columns={'signal_date': 'trade_date'})
    panel = frame.merge(eligible, on=KEYS, validate='one_to_one')
    panel = memberships(root, panel).reset_index(drop=True)
    panel['board_regime'] = board_regime(panel)
    panel = panel.merge(liquidity, on=KEYS, validate='one_to_one')
    panel = panel.merge(daily[['trade_date', 'breadth_state']], on='trade_date', validate='many_to_one')
    directions = _directions(root, head)
    masks = {'SCORED': panel, 'BUY_ELIGIBLE': panel.loc[panel.eligible], 'TOP2': panel.loc[panel.top2],
             'FILLED': panel.loc[panel.filled]}
    records = {'Y': [], 'M': [], 'states': []}
    for name, sample in masks.items():
        for frequency in ('Y', 'M'):
            records[frequency].extend(_stat_rows(sample, head, directions, name, frequency=frequency))
        for state in ('breadth_state', 'board_regime', 'liquidity'):
            records['states'].extend(_stat_rows(sample, head, directions, name, state_key=state))
    return records


def _market_period(project, root, daily):
    candidates = pd.read_parquet(root / 'data/five_candidates.parquet',
                                 columns=KEYS + ['g0_amount_log', 'label_e2_net', 'next2_date'])
    candidates = candidates.loc[candidates.trade_date.ge('2018-01-01')].copy()
    liquidity = candidates.groupby('trade_date').g0_amount_log.rank(pct=True)
    candidates['liquidity'] = np.select([liquidity.le(1 / 3), liquidity.ge(2 / 3)], ['LOW', 'HIGH'], default='MIDDLE')
    candidates.loc[liquidity.isna(), 'liquidity'] = 'UNKNOWN'
    candidates['board_regime'] = board_regime(candidates)
    opens = pd.read_parquet(root / 'data/opening_quotes.parquet', columns=KEYS + ['known_gap', 'open_reason'])
    candidates = candidates.merge(opens, on=KEYS, validate='one_to_one')
    candidates['eligible'] = candidates.known_gap.ge(GAP_FLOOR) & candidates.open_reason.eq('ok')
    candidates['mature_net'] = candidates.label_e2_net.where(candidates.next2_date.le(LAST) & candidates.eligible)
    old, new, _ = sources(project)
    value = _range(old, new, 'daily_valuation', KEYS + ['market_cap', 'available_at'], start=date(2018, 1, 1))
    value = value.loc[pd.to_datetime(value.available_at).dt.normalize().le(value.trade_date) & value.market_cap.gt(0), KEYS + ['market_cap']]
    candidates = candidates.merge(value, on=KEYS, how='left', validate='one_to_one')
    market = daily.loc[daily.trade_date.ge('2018-01-01')]
    records = []
    for freq in ('Y', 'M'):
        by_period = candidates.groupby(candidates.trade_date.dt.to_period(freq))
        for period, quote in market.groupby(market.trade_date.dt.to_period(freq)):
            cohort = by_period.get_group(period) if period in by_period.groups else candidates.iloc[:0]
            records.append({'frequency': freq, 'period': str(period), 'sessions': len(quote),
                            'market_equal_weight_return': (1 + quote.market_return).prod() - 1,
                            'market_daily_volatility': quote.market_return.std(),
                            'median_amount_proxy_cny': quote.amount_proxy_cny.median(),
                            'mean_limit_up_supply': quote.market_limit_count.mean(),
                            'candidate_rows': len(cohort), 'eligible_share': cohort.eligible.mean(),
                            'median_open_gap': cohort.known_gap.median(), 'mean_legal_post_entry_net': cohort.mature_net.mean(),
                            'median_market_cap_cny': cohort.market_cap.median(),
                            'market_cap_coverage': cohort.market_cap.notna().mean(),
                            **{f'weight_{b.lower()}': cohort.board_regime.eq(b).mean()
                               for b in sorted(candidates.board_regime.unique())}})
    write_text(root / 'market_context_by_period.csv', pd.DataFrame(records).to_csv(index=False))
    return candidates[KEYS + ['liquidity']]


def run(root):
    daily = _market(root)
    liquidity = _market_period(root.parents[1], root, daily)
    data = [_head(root, head, daily, liquidity) for head in HEADS]
    for key, target in [('Y', 'factor_head_year_metrics.csv'), ('M', 'factor_head_month_metrics.csv'),
                        ('states', 'factor_state_effects.csv')]:
        rows = pd.DataFrame([item for result in data for item in result[key]])
        write_text(root / target, rows.to_csv(index=False))
    write_json(root / 'audit/factor_diagnostics.json', {
        'label_cutoff': str(LAST.date()), 'samples': list(ACTIVE), 'heads': {h.name: len(h.features) for h in HEADS},
        'min_rank_ic_names_per_day': 3, 'top2_note': 'Counts and outcome distributions are available with fewer than 3 names',
        'market_amount_policy': 'raw close times reported volume, named proxy', 'date_zone': 'Asia/Shanghai',
        'liquidity_buckets': 'same close candidate log-amount ranks, descriptive only'})
