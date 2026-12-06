"""
Jessica Liu
CSE 163 AC

Tests the functions in analysis.py. Each test uses a small input where
the expected answer was worked out by hand, either from test_data.csv
(the same 10-row file used by test_air_quality.py) or from a tiny
DataFrame built in the test.
"""

import math
import os
import tempfile

import numpy as np
import pandas as pd

import air_quality
import analysis

TEST_FILE = 'test_data.csv'


def load_test_daily() -> pd.DataFrame:
    """
    Returns the daily county DataFrame for test_data.csv with a period
    column added, the same way analysis.main builds it.
    """
    raw = air_quality.load_king_county([TEST_FILE])
    daily = air_quality.daily_county(air_quality.clean_readings(raw))
    daily['period'] = daily['year'].apply(air_quality.period_label)
    return daily


def make_daily(rows: list[tuple[str, float, float]]) -> pd.DataFrame:
    """
    Takes a list of (date, mean_pm25, max_pm25) tuples and returns a
    daily county DataFrame in the same format as
    air_quality.daily_county, with year, month and period columns.
    """
    daily = pd.DataFrame(rows, columns=['date', 'mean_pm25', 'max_pm25'])
    daily['date'] = pd.to_datetime(daily['date'])
    daily = daily.set_index('date')
    daily['year'] = daily.index.year
    daily['month'] = daily.index.month
    daily['period'] = daily['year'].apply(air_quality.period_label)
    return daily


def test_load_readings() -> None:
    """
    Tests that the readings loaded from a cleaned CSV match the readings
    made by cleaning the raw file, using a folder with no EPA files in
    it so load_readings has to fall back to the CSV.
    """
    raw = air_quality.load_king_county([TEST_FILE])
    expected = air_quality.clean_readings(raw)
    with tempfile.TemporaryDirectory() as folder:
        clean_file = os.path.join(folder, 'clean.csv')
        expected.to_csv(clean_file, index=False)
        readings = analysis.load_readings(folder, clean_file)
    assert len(expected) == len(readings)
    assert list(expected['date']) == list(readings['date'])
    assert list(expected['Arithmetic Mean']) == list(
        readings['Arithmetic Mean'])


def test_fire_season_counts() -> None:
    """
    Tests the July to October counts on test_data.csv. In 2014 only
    August 1 is in the fire season and it is unhealthy (max 40). In 2020
    July 4 (5.0) and September 12 (max 150) are in the fire season, and
    only September 12 is unhealthy. January 15 is left out.
    """
    counts = analysis.fire_season_counts(load_test_daily())
    assert [2014, 2020] == list(counts.index)
    assert [1, 2] == list(counts['monitored_days'])
    assert [1, 1] == list(counts['unhealthy_days'])
    assert [1.0, 0.5] == list(counts['unhealthy_share'])


def test_trend_test() -> None:
    """
    Tests a perfectly increasing series, where the rank correlation is 1
    and every pair of years has a slope of 2, and a perfectly decreasing
    one, where the one-sided p-value for an upward trend is large.
    """
    years = [2000, 2001, 2002, 2003, 2004]
    rising = pd.Series([1, 3, 5, 7, 9], index=years)
    result = analysis.trend_test(rising)
    assert 5 == result['n_years']
    assert math.isclose(1.0, result['spearman_rho'])
    assert result['spearman_p'] < 0.05
    assert math.isclose(2.0, result['theil_sen_slope'])
    falling = pd.Series([9, 7, 5, 3, 1], index=years)
    result = analysis.trend_test(falling)
    assert math.isclose(-1.0, result['spearman_rho'])
    assert result['spearman_p'] > 0.95
    assert math.isclose(-2.0, result['theil_sen_slope'])


def test_hedges_g() -> None:
    """
    Tests Hedges' g for [1, 2, 3] and [3, 4, 5]. Both have a standard
    deviation of 1 and the means differ by 2, so Cohen's d is 2. The
    correction is 1 - 3 / (4 * 6 - 9) = 0.8, so g is 1.6.
    """
    g = analysis.hedges_g(np.array([1, 2, 3]), np.array([3, 4, 5]))
    assert math.isclose(1.6, g)


def test_cliffs_delta() -> None:
    """
    Tests Cliff's delta when every later value is higher (1), when every
    later value is lower (-1) and when both groups are the same (0).
    """
    assert math.isclose(1.0, analysis.cliffs_delta(np.array([1, 2]),
                                                   np.array([3, 4])))
    assert math.isclose(-1.0, analysis.cliffs_delta(np.array([3, 4]),
                                                    np.array([1, 2])))
    assert math.isclose(0.0, analysis.cliffs_delta(np.array([1, 2, 3]),
                                                   np.array([1, 2, 3])))


def test_compare_periods() -> None:
    """
    Tests the summary numbers for two small groups worked out by hand:
    early [1, 2, 3] and late [3, 4, 5] have means 2 and 4, so the
    difference is 2 and its confidence interval must contain 2.
    """
    result = analysis.compare_periods(pd.Series([1, 2, 3]),
                                      pd.Series([3, 4, 5]))
    assert 3 == result['n_early']
    assert 3 == result['n_late']
    assert math.isclose(2.0, result['mean_early'])
    assert math.isclose(4.0, result['mean_late'])
    assert math.isclose(2.0, result['mean_difference'])
    assert result['ci_low'] < 2.0 < result['ci_high']
    assert math.isclose(1.6, result['hedges_g'])
    assert 0 < result['welch_p'] < 0.05


def test_year_bootstrap() -> None:
    """
    Tests the year-level bootstrap when every day in 2000-2014 is 1.0
    and every day in 2015-2025 is 3.0. Any resample of years gives the
    same means, so the difference and both ends of the interval are 2.
    """
    rows = [('2010-08-01', 1.0, 1.0), ('2010-08-02', 1.0, 1.0),
            ('2011-08-01', 1.0, 1.0), ('2020-08-01', 3.0, 3.0),
            ('2021-08-01', 3.0, 3.0), ('2021-08-02', 3.0, 3.0)]
    result = analysis.year_bootstrap(make_daily(rows), 'mean_pm25',
                                     np.mean, samples=200)
    assert math.isclose(2.0, result['difference'])
    assert math.isclose(2.0, result['ci_low'])
    assert math.isclose(2.0, result['ci_high'])


def test_three_dimensions() -> None:
    """
    Tests the frequency, typical and severity summaries for two small
    periods. 2010 has three days with maxes 10, 40 and 60 (two unhealthy,
    one "Unhealthy" for everyone). 2020 has two days with maxes 5 and 20 (none
    unhealthy).
    """
    rows = [('2010-08-01', 8.0, 10.0), ('2010-08-02', 30.0, 40.0),
            ('2010-08-03', 50.0, 60.0), ('2020-08-01', 4.0, 5.0),
            ('2020-08-02', 16.0, 20.0)]
    result = analysis.three_dimensions(make_daily(rows))
    early = result.loc['2000-2014']
    late = result.loc['2015-2025']
    assert 3 == early['monitored_days']
    assert 2 == early['unhealthy_days']
    assert math.isclose(2 / 3, early['unhealthy_share'])
    assert 1 == early['unhealthy_for_all_days']
    assert math.isclose(30.0, early['median_pm25'])
    assert math.isclose(50.0, early['max_pm25'])
    assert 0 == late['unhealthy_days']
    assert math.isclose(10.0, late['median_pm25'])
    assert math.isclose(10.0, late['mean_pm25'])


def test_worst_months() -> None:
    """
    Tests that the two highest months are kept for each period, in order
    from highest to lowest.
    """
    means = pd.DataFrame({'period': ['2000-2014'] * 3 + ['2015-2025'] * 3,
                          'month': [1, 8, 11, 1, 8, 9],
                          'mean_pm25': [9.0, 7.0, 11.0, 6.0, 9.5, 10.0]})
    result = analysis.worst_months(means)
    assert [11, 1, 9, 8] == list(result['month'])


def test_late_september_days() -> None:
    """
    Tests that only September 15 to 30 count. September 14 (unhealthy)
    and October 1 (unhealthy) are left out, September 15 is unhealthy
    and September 30 is not. Years with no late September days get 0.
    """
    rows = [('2019-08-01', 5.0, 5.0), ('2020-09-14', 40.0, 50.0),
            ('2020-09-15', 30.0, 36.0), ('2020-09-30', 5.0, 6.0),
            ('2020-10-01', 40.0, 50.0)]
    result = analysis.late_september_days(make_daily(rows))
    assert [2019, 2020] == list(result.index)
    assert [0, 2] == list(result['monitored_days'])
    assert [0, 1] == list(result['unhealthy_days'])


def test_smoke_calendar() -> None:
    """
    Tests the July to October calendar on test_data.csv. 2014 has only
    August 1 (max 40) and 2020 has July 4 (5) and September 12 (max 150).
    January 15 is outside the fire season, so it is not a column. Days a
    year did not report are missing.
    """
    calendar = analysis.smoke_calendar(load_test_daily())
    assert [2014, 2020] == list(calendar.index)
    assert ['07-04', '08-01', '09-12'] == list(calendar.columns)
    assert math.isclose(40.0, calendar.loc[2014, '08-01'])
    assert math.isclose(150.0, calendar.loc[2020, '09-12'])
    assert pd.isna(calendar.loc[2014, '07-04'])


def make_readings() -> pd.DataFrame:
    """
    Returns monitor-level readings for three sites over four days in
    September 2020, where site A is always highest and site C always
    lowest, plus one day outside the window.
    """
    rows = []
    values = {'A': [60, 80, 40, 20], 'B': [50, 70, 30, 10],
              'C': [40, 60, 20, 5]}
    for site, site_values in values.items():
        for day, value in enumerate(site_values):
            rows.append({'Local Site Name': site, 'Latitude': 47.0,
                         'Longitude': -122.0,
                         'date': pd.Timestamp(2020, 9, 10 + day),
                         'Arithmetic Mean': value})
    rows.append({'Local Site Name': 'A', 'Latitude': 47.0,
                 'Longitude': -122.0, 'date': pd.Timestamp(2020, 10, 1),
                 'Arithmetic Mean': 500})
    return pd.DataFrame(rows)


def test_site_event_summary() -> None:
    """
    Tests the per-site summary for September 10-13, 2020. Site A has mean
    (60 + 80 + 40 + 20) / 4 = 50, max 80 and three unhealthy days. The
    October 1 reading is outside the window and must be ignored.
    """
    sites = analysis.site_event_summary(make_readings(), '2020-09-10',
                                        '2020-09-13')
    assert ['A', 'B', 'C'] == list(sites.index)
    assert 4 == sites.loc['A', 'days']
    assert math.isclose(50.0, sites.loc['A', 'mean_pm25'])
    assert math.isclose(80.0, sites.loc['A', 'max_pm25'])
    assert 3 == sites.loc['A', 'unhealthy_days']
    assert 2 == sites.loc['C', 'unhealthy_days']


def test_site_comparison_test() -> None:
    """
    Tests the Friedman test when the three sites rank in the same order
    on every one of the four days, so Kendall's W is exactly 1.
    """
    result = analysis.site_comparison_test(make_readings(), '2020-09-10',
                                           '2020-09-13')
    assert 3 == result['sites']
    assert 4 == result['days']
    assert math.isclose(1.0, result['kendall_w'])
    assert result['friedman_p'] < 0.05


def test_format_dict() -> None:
    """
    Tests that floats are rounded to 4 significant digits and other
    values are printed as they are.
    """
    text = analysis.format_dict({'n': 3, 'p': 0.123456, 'name': 'x'})
    assert 'n = 3, p = 0.1235, name = x' == text


def main():
    test_load_readings()
    test_fire_season_counts()
    test_trend_test()
    test_hedges_g()
    test_cliffs_delta()
    test_compare_periods()
    test_year_bootstrap()
    test_three_dimensions()
    test_worst_months()
    test_late_september_days()
    test_smoke_calendar()
    test_site_event_summary()
    test_site_comparison_test()
    test_format_dict()
    print('All analysis tests passed!')


if __name__ == '__main__':
    main()
