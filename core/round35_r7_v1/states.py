"""Build previous-close inputs for the generic daily factor task."""
import numpy as np
import pandas as pd

from core.round27.io import write_json, write_parquet
from core.round30_r7_v1.baseline import KEYS, fit_panel
from core.round7.contract import FIVE_HEAD, GAP_FLOOR, TEN_HEAD
from core.stock_readonly import sha256_file

from .contract import EXPERT_FIELD, EXTENSION
from .diagnostics import _market, board_regime
from .pairs import CLOSE

CONTROL_FIELDS = ('recent_edge', 'recent_sign', 'trend20', 'volatility20', 'ecology20')
MECHANISM_FIELDS = ('opening_spread', 'post_entry_spread', 'outside_reference_fraction', 'normalized_location_shift')
LAST = pd.Timestamp(EXTENSION[1])
SEAL = 'fb_close_seal_streak_norm'


def _sources(root):
    five = pd.read_parquet(root / 'data/five_candidates.parquet')
    fields = KEYS + [TEN_HEAD.target, TEN_HEAD.label_end_column]
    ten = pd.read_parquet(root / 'data/ten_candidates.parquet', columns=fields)
    opening = pd.read_parquet(root / 'data/opening_quotes.parquet',
                              columns=KEYS + ['entry_date', 'known_gap', 'open_reason'])
    panel = five.merge(ten, on=KEYS, validate='one_to_one').merge(opening, on=KEYS, validate='one_to_one')
    panel['board_regime'] = board_regime(panel)
    panel['year'] = panel.trade_date.dt.year
    prior = pd.read_parquet(root / 'data/five_train.parquet')
    return panel, prior


def _cohort_spreads(panel, train):
    blocks = []
    for year, rows in panel.groupby('year'):
        if year < 2018:
            continue
        fit = fit_panel(FIVE_HEAD, train, year)
        lo, hi = fit.g0_amount_log.quantile([1 / 3, 2 / 3])
        rows = rows.loc[rows.open_reason.eq('ok') & rows.known_gap.ge(GAP_FLOOR)].copy()
        rows['liquidity'] = np.select([rows.g0_amount_log.le(lo), rows.g0_amount_log.ge(hi)], [0, 2], default=1)
        for field in (EXPERT_FIELD, SEAL):
            p = rows.loc[rows[field].notna() & rows.g0_amount_log.notna()].copy()
            lo_value, hi_value = fit[field].quantile([1 / 3, 2 / 3])
            if lo_value >= hi_value:
                continue
            p['bucket'] = np.select([p[field].le(lo_value), p[field].ge(hi_value)], ['lo', 'hi'], default='middle')
            p = p.loc[p.bucket.ne('middle')]
            group = ['trade_date', 'board_regime', 'liquidity', 'bucket']
            p['has_label'] = p[TEN_HEAD.target].notna() & p[TEN_HEAD.label_end_column].le(LAST)
            g = p.groupby(group, observed=True).agg(
                size=('known_gap', 'size'), labels=('has_label', 'sum'), opening=('known_gap', 'mean'),
                payoff=(TEN_HEAD.target, 'mean'), maturity=(TEN_HEAD.label_end_column, 'max'))
            if not {'lo', 'hi'}.issubset(g.index.get_level_values('bucket')):
                continue
            a, b = (g.xs(x, level='bucket') for x in ('lo', 'hi'))
            a, b = a.align(b, join='inner', axis=0)
            if len(a):
                pending = a['size'].ne(a.labels) | b['size'].ne(b.labels)
                matched = pd.DataFrame({
                    'opening_spread': b.opening - a.opening, 'post_entry_spread': b.payoff - a.payoff,
                    'available': pd.concat([a.maturity, b.maturity], axis=1).max(axis=1) + CLOSE,
                    'pending': pending, 'matching_names': np.minimum(a['size'], b['size']),
                }).reset_index()
                matched['signal_field'] = field
                blocks.append(matched)
    if not blocks:
        raise ValueError('No matched cohort contains both formation groups')
    return pd.concat(blocks, ignore_index=True)


def _drift(panel, train):
    blocks, audit = [], []
    for year, group in panel.groupby('year'):
        if year < 2018:
            continue
        fit = fit_panel(FIVE_HEAD, train, year)
        series = fit[EXPERT_FIELD]
        lo, center, hi = series.quantile([.05, .50, .95])
        iqr = series.quantile(.75) - series.quantile(.25)
        audit.append({'year': int(year), 'reference_start': str(fit.trade_date.min().date()),
                      'training_label_end': str(fit[FIVE_HEAD.label_end_column].max().date()),
                      'low': lo, 'median': center, 'high': hi, 'iqr': iqr})
        x = group[['trade_date', EXPERT_FIELD]].copy()
        x['outside'] = (x[EXPERT_FIELD].lt(lo) | x[EXPERT_FIELD].gt(hi)).astype(float).where(x[EXPERT_FIELD].notna())
        z = x.groupby('trade_date').agg(
            outside_reference_fraction=('outside', 'mean'), median=(EXPERT_FIELD, 'median'),
            valid=(EXPERT_FIELD, 'count'), names=(EXPERT_FIELD, 'size'))
        z['normalized_location_shift'] = (z['median'] - center) / iqr if iqr > 0 else np.nan
        fields = ['outside_reference_fraction', 'normalized_location_shift']
        z.loc[z.valid.div(z.names).lt(.8), fields] = np.nan
        blocks.append(z[fields].reset_index())
    return pd.concat(blocks, ignore_index=True), audit


def _recent(pairs, asof):
    recent = pairs.loc[pairs.available_at.le(asof) & pairs.edge.notna()].tail(120).edge
    if len(recent) < 60:
        return np.nan, np.nan
    shrink = float(recent.sum() / (len(recent) + 30))
    signs = float(np.mean(np.sign(recent.to_numpy().reshape(4, 30).mean(axis=1)))) if len(recent) == 120 else np.nan
    return shrink, signs


def _opening(cohorts, asof):
    known = cohorts.loc[cohorts.available.le(asof) & ~cohorts.pending]
    dates = known.trade_date.drop_duplicates().sort_values().tail(120)
    if len(dates) < 30:
        return (np.nan, np.nan)
    ready = known.loc[known.trade_date.isin(dates)]
    weights = ready.matching_names
    return tuple(float(np.average(ready[key], weights=weights)) for key in ('opening_spread', 'post_entry_spread'))


def run(root):
    panel, train = _sources(root)
    cohorts = _cohort_spreads(panel, train)
    drift, reference = _drift(panel, train)
    write_parquet(root / 'private/matched_opening_outcomes.parquet', cohorts)
    write_json(root / 'audit/input_stability.json', {
        'reference': reference, 'measurement_error_evidence': 'UNAVAILABLE', 'perturbation_metric': 'DIAGNOSTIC_ONLY'})
    pairs = pd.read_parquet(root / 'private/matured_pairs.parquet')
    market = _market(root)
    cal = market.set_index('trade_date')
    scale = drift.set_index('trade_date')
    rows = []
    # Each state row is keyed to the entry session. All sources originate on earlier sessions.
    for signal, entry in pairs[['signal_date', 'entry_date']].itertuples(index=False, name=None):
        asof = signal + CLOSE
        recent = _recent(pairs, asof)
        spread = _opening(cohorts, asof)
        raw = scale.loc[signal] if signal in scale.index else pd.Series(dtype=float)
        ctrl = cal.loc[signal] if signal in cal.index else pd.Series(dtype=float)
        rows.append({'date': entry, 'signal_date': signal, 'available_at': asof,
                     'recent_edge': recent[0], 'recent_sign': recent[1], 'opening_spread': spread[0],
                     'post_entry_spread': spread[1],
                     **{field: raw.get(field, np.nan) for field in MECHANISM_FIELDS[2:]},
                     **{field: ctrl.get(field, np.nan) for field in CONTROL_FIELDS[2:]}})
    frame = pd.DataFrame(rows)
    if not frame.date.is_unique or not frame.date.is_monotonic_increasing or not (frame.available_at < frame.date).all():
        raise ValueError('Invalid previous-close decision clock')
    path = root / 'private/state_inputs.parquet'
    write_parquet(path, frame)
    write_json(root / 'audit/state_inputs.json', {
        'source_sha256': {name: sha256_file(root / name) for name in (
            'data/five_candidates.parquet', 'data/ten_candidates.parquet', 'data/opening_quotes.parquet',
            'data/five_train.parquet', 'private/matured_pairs.parquet')},
        'panel_sha256': sha256_file(path), 'fields': list(MECHANISM_FIELDS), 'controls': list(CONTROL_FIELDS),
        'close': '16:00 Asia/Shanghai after recorded trading-session close',
        'opening_matching': 'board rule × prior-window log amount tercile, common matured outcomes, same restriction on both groups',
        'coverage': {field: float(frame[field].notna().mean()) for field in (*MECHANISM_FIELDS, *CONTROL_FIELDS)}})
    return frame
