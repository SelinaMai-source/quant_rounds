# Round39 · Seven daily market indicators

This standalone methods branch contains internally designed measures and aggregated sensitivity counts. It excludes model inputs, trading rules, portfolio results, and raw market data.

[Implementation](styles.py) · [Aggregate results](summary.csv) · [Causality check](test_styles.py)

Pass a pandas DataFrame with one row per trading day to indicators(). Supply an ascending, unique DatetimeIndex and use decimal returns. Inputs must be available by the close of the indexed session. Each output also has a rolling percentile over 126 sessions with a minimum history of 60.

| Input | Meaning | Transformation |
|---|---|---|
| market_up_ratio | Share of advancing names | 5-day mean |
| size_spread | Equal-weight return of bottom 30% minus top 30% by prior-session capitalization | 10-day sum |
| cross_vol | Sample standard deviation of individual daily returns | 5-day mean |
| ew_return | Equal-weight market return | 10-day sum |
| market_seal_success_rate | Share of limit touches that close at the upper limit | 5-day mean |
| market_limit_count | Upper-limit count | log1p of count less log1p of previous 20-day mean |
| prev_limit_relimit_rate | Repeat rate among previous upper-limit closes | 5-day mean |

Each test compares the mean change in a rank correlation across the top and bottom terciles of a state variable. Positive differences indicate a larger effect in the top tercile. HAC uses 20 lags. Holm adjustment spans all 189 comparisons within each period. The development sample (screen, 2018–2025) yielded no adjusted discoveries. The previously examined follow-up (check, January–November 2026) yielded one. That result alone does not establish stability.

Run the offline check with Python, pandas, scipy, numpy and pytest installed.

~~~bash
python -m pytest -q
~~~
