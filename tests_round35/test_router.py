from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / 'CoAlpha/.local/public-factor-v2/src'))

from core.round35_r7_v1.contract import E0, E1
from core.round35_r7_v1.router import _holm, decide, splice, switches


def test_rebalance_schedules_use_first_exchange_session():
    dates = pd.DatetimeIndex(['2025-12-31', '2026-01-05', '2026-01-06', '2026-01-12',
                              '2026-02-02', '2026-03-02', '2026-04-01', '2026-07-01'])
    assert dates[switches(dates, 'monthly')].strftime('%m-%d').tolist() == [
        '12-31', '01-05', '02-02', '03-02', '04-01', '07-01']
    assert dates[switches(dates, 'bimonthly')].strftime('%m-%d').tolist() == ['12-31', '01-05', '03-02', '07-01']
    assert dates[switches(dates, 'quarterly')].strftime('%m-%d').tolist() == ['12-31', '01-05', '04-01', '07-01']
    assert dates[switches(dates, 'semiannual')].strftime('%m-%d').tolist() == ['12-31', '01-05', '07-01']
    assert dates[switches(dates, 'weekly')].strftime('%m-%d').tolist() == [
        '12-31', '01-05', '01-12', '02-02', '03-02', '04-01', '07-01']


def test_elapsed_decisions_ignore_late_labels_and_hold_the_chosen_expert():
    date = pd.bdate_range('2018-01-01', '2020-03-16')
    state = pd.DataFrame({'date': date, 'signal_date': date - pd.offsets.BDay(1),
                          'available_at': date - pd.Timedelta(hours=8)})
    feature = pd.DataFrame({'date': date, 'value': np.arange(len(date), dtype=float)})
    targets = feature.rename(columns={'value': 'target'}).assign(
        target=lambda x: x.target / 100000, label_end_time=date + pd.Timedelta(days=35),
        target_end=date + pd.Timedelta(days=28))
    maturity = {expert: {'2019': '2018-12-27', '2020': '2019-12-30'} for expert in (E0, E1)}
    kwargs = {'identity': 'test', 'expert_training': maturity}
    before = decide(state, feature, targets, 'monthly', '2020-01-01', **kwargs)
    targets.loc[targets.label_end_time.ge('2020-01-01'), 'target'] = -1000.
    after = decide(state, feature, targets, 'monthly', '2020-01-01', **kwargs)
    pd.testing.assert_frame_equal(before, after)
    assert before.loc[before.entry_date.lt('2020-01-01'), 'expert_id'].eq(E0).all()
    assert before.loc[before.entry_date.ge('2020-01-01'), 'expert_id'].eq(E1).all()
    assert (pd.to_datetime(before.label_end_time.dropna()) < before.train_cutoff.dropna()).all()


def test_splice_controls_use_the_exact_underlying_rankings():
    dates = pd.date_range('2025-01-01', periods=3)
    a = pd.DataFrame({'signal_date': dates, 'instrument_id': 'A', 'score': 1.})
    b = a.assign(instrument_id='B')
    both = {E0: a, E1: b}
    pd.testing.assert_frame_equal(splice(both, []), a)
    pd.testing.assert_frame_equal(splice(both, dates), b)
    assert splice(both, dates[1:2]).instrument_id.tolist() == ['A', 'B', 'A']
    assert np.allclose(_holm([.04, .01, .03]), [.06, .03, .06])
