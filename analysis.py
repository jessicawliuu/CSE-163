"""
Jessica Liu
CSE 163 AC

Final analysis for "Up in Smoke: Wildfire Smoke and Air Quality in
Seattle, 2000-2025". Uses the cleaned King County PM2.5 data from
air_quality.py to answer the four research questions, runs the result
validity checks (trend tests, period comparisons with effect sizes and
confidence intervals, a year-level bootstrap and a sensitivity check
without the low-coverage years), and saves the figures and the
interactive Plotly map used in the report. All results are printed and
also written to results.txt.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
from scipy import stats

import air_quality

FIGURE_FOLDER = 'figures'
RESULTS_FILE = 'results.txt'
FIRE_MONTHS = [7, 8, 9, 10]
LOW_COVERAGE_YEARS = [2006, 2007, 2008, 2009, 2010]
UNHEALTHY_PM25 = air_quality.UNHEALTHY_PM25
UNHEALTHY_FOR_ALL_PM25 = 55.5  # start of the EPA "Unhealthy" category
BOOTSTRAP_SAMPLES = 10000
SEED = 163


def load_readings(data_folder: str, clean_file: str) -> pd.DataFrame:
    """
    Returns the cleaned King County readings. If data_folder holds the
    yearly EPA files, they are loaded and cleaned with air_quality.py.
    Otherwise the readings are read from clean_file, the cleaned CSV that
    air_quality.py saves, so the analysis can run without the 115 MB of
    raw files.
    """
    paths = []
    if os.path.isdir(data_folder):
        for name in sorted(os.listdir(data_folder)):
            if name.startswith('daily_88101_'):
                paths.append(os.path.join(data_folder, name))
    if len(paths) > 0:
        raw = air_quality.load_king_county(paths)
        return air_quality.clean_readings(raw)
    return pd.read_csv(clean_file, parse_dates=['date'], low_memory=False)


def fire_season_counts(daily: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the daily county DataFrame and returns one row per year with
    the number of July to October days that had a reading
    ('monitored_days'), the number of those days where the highest
    monitor was at or above UNHEALTHY_PM25 ('unhealthy_days'), and the
    share of monitored days that were unhealthy ('unhealthy_share').
    """
    fire = daily[daily['month'].isin(FIRE_MONTHS)].copy()
    fire['unhealthy'] = fire['max_pm25'] >= UNHEALTHY_PM25
    by_year = fire.groupby('year')['unhealthy']
    counts = pd.DataFrame({'monitored_days': by_year.size(),
                           'unhealthy_days': by_year.sum()})
    counts['unhealthy_days'] = counts['unhealthy_days'].astype(int)
    counts['unhealthy_share'] = (counts['unhealthy_days'] /
                                 counts['monitored_days'])
    return counts


def trend_test(counts: pd.Series) -> dict:
    """
    Takes a Series of yearly values indexed by year and returns a dict
    describing the trend over time: the Spearman rank correlation and
    its one-sided p-value (alternative: values increase with year), and
    the Theil-Sen slope (change per year) with its 95% confidence
    interval. The Theil-Sen slope is the median of the slopes between
    every pair of years, so a few extreme years cannot pull it around
    the way they pull an ordinary least squares line.
    """
    years = counts.index.to_numpy()
    values = counts.to_numpy()
    spearman = stats.spearmanr(years, values, alternative='greater')
    slope, intercept, low, high = stats.theilslopes(values, years)
    return {'n_years': len(years),
            'spearman_rho': spearman.statistic,
            'spearman_p': spearman.pvalue,
            'theil_sen_slope': slope,
            'slope_ci_low': low,
            'slope_ci_high': high}


def hedges_g(early: np.ndarray, late: np.ndarray) -> float:
    """
    Returns Hedges' g, the standardized difference between the means of
    two samples (late minus early) using the pooled standard deviation,
    with the small-sample correction. Around 0.2 is usually called a
    small effect, 0.5 medium and 0.8 large.
    """
    n1 = len(early)
    n2 = len(late)
    pooled = np.sqrt(((n1 - 1) * np.var(early, ddof=1) +
                      (n2 - 1) * np.var(late, ddof=1)) / (n1 + n2 - 2))
    correction = 1 - 3 / (4 * (n1 + n2) - 9)
    return (np.mean(late) - np.mean(early)) / pooled * correction


def cliffs_delta(early: np.ndarray, late: np.ndarray) -> float:
    """
    Returns Cliff's delta, the probability that a random value from late
    is higher than a random value from early minus the probability that
    it is lower. It ranges from -1 to 1 and, unlike a difference in
    means, is not driven by a few extreme values.
    """
    u_stat = stats.mannwhitneyu(late, early).statistic
    return 2 * u_stat / (len(early) * len(late)) - 1


def compare_periods(early: pd.Series, late: pd.Series) -> dict:
    """
    Takes the values for the 2000-2014 period and the 2015-2025 period
    and returns a dict with the size and mean of each group, the
    difference in means with a 95% Welch confidence interval, the
    one-sided Welch t-test and Mann-Whitney U p-values (alternative:
    2015-2025 is higher), Hedges' g and Cliff's delta.
    """
    early = early.to_numpy(dtype=float)
    late = late.to_numpy(dtype=float)
    welch = stats.ttest_ind(late, early, equal_var=False,
                            alternative='greater')
    two_sided = stats.ttest_ind(late, early, equal_var=False)
    ci = two_sided.confidence_interval(0.95)
    mann_whitney = stats.mannwhitneyu(late, early, alternative='greater')
    return {'n_early': len(early),
            'n_late': len(late),
            'mean_early': np.mean(early),
            'mean_late': np.mean(late),
            'median_early': np.median(early),
            'median_late': np.median(late),
            'mean_difference': np.mean(late) - np.mean(early),
            'ci_low': ci.low,
            'ci_high': ci.high,
            'welch_p': welch.pvalue,
            'mann_whitney_p': mann_whitney.pvalue,
            'hedges_g': hedges_g(early, late),
            'cliffs_delta': cliffs_delta(early, late)}


def year_bootstrap(days: pd.DataFrame, column: str, statistic,
                   samples: int = BOOTSTRAP_SAMPLES,
                   seed: int = SEED) -> dict:
    """
    Takes daily rows with 'year' and 'period' columns, the column to
    summarize, and a function that turns an array of daily values into
    one number (for example np.mean). Returns the difference in that
    statistic (2015-2025 minus 2000-2014) and a 95% percentile bootstrap
    confidence interval. Whole years are resampled with replacement
    within each period, so a multi-day smoke event always stays
    together. This respects the fact that consecutive days are not
    independent.
    """
    rng = np.random.default_rng(seed)
    groups = {}
    for period in ['2000-2014', '2015-2025']:
        in_period = days[days['period'] == period]
        groups[period] = [year_rows[column].to_numpy()
                          for _, year_rows in in_period.groupby('year')]
    observed = (statistic(np.concatenate(groups['2015-2025'])) -
                statistic(np.concatenate(groups['2000-2014'])))
    differences = []
    for _ in range(samples):
        values = {}
        for period, years in groups.items():
            picks = rng.integers(0, len(years), len(years))
            values[period] = statistic(
                np.concatenate([years[i] for i in picks]))
        differences.append(values['2015-2025'] - values['2000-2014'])
    low, high = np.percentile(differences, [2.5, 97.5])
    return {'difference': observed, 'ci_low': low, 'ci_high': high}


def three_dimensions(daily: pd.DataFrame) -> pd.DataFrame:
    """
    Takes daily county rows for one season (with a 'period' column) and
    returns one row per period that summarizes the three dimensions of
    air quality used in the report: frequency (unhealthy days per year
    and the share of monitored days that were unhealthy), typical air
    (median and mean of the county daily mean) and severity (the 99th
    percentile day, the worst day and the number of days at or above
    UNHEALTHY_FOR_ALL_PM25 at any monitor).
    """
    rows = []
    for period, group in daily.groupby('period'):
        unhealthy = group['max_pm25'] >= UNHEALTHY_PM25
        rows.append({
            'period': period,
            'years': group['year'].nunique(),
            'monitored_days': len(group),
            'unhealthy_days': int(unhealthy.sum()),
            'unhealthy_per_year': unhealthy.sum() / group['year'].nunique(),
            'unhealthy_share': unhealthy.mean(),
            'median_pm25': group['mean_pm25'].median(),
            'mean_pm25': group['mean_pm25'].mean(),
            'p99_pm25': group['mean_pm25'].quantile(0.99),
            'max_pm25': group['mean_pm25'].max(),
            'unhealthy_for_all_days': int(
                (group['max_pm25'] >= UNHEALTHY_FOR_ALL_PM25).sum())})
    return pd.DataFrame(rows).set_index('period')


def worst_months(means: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the monthly means DataFrame from air_quality.monthly_means and
    returns the two months with the highest average PM2.5 in each
    period.
    """
    ranked = means.sort_values('mean_pm25', ascending=False)
    top_two = ranked.groupby('period').head(2)
    return top_two.sort_values(['period', 'mean_pm25'],
                               ascending=[True, False])


def late_september_days(daily: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the daily county DataFrame and returns one row per year with
    the number of monitored days and unhealthy days from September 15 to
    September 30, the two weeks before UW's autumn quarter starts.
    """
    late_sept = daily[(daily['month'] == 9) & (daily.index.day >= 15)]
    unhealthy = late_sept['max_pm25'] >= UNHEALTHY_PM25
    by_year = unhealthy.groupby(late_sept['year'])
    result = pd.DataFrame({'monitored_days': by_year.size(),
                           'unhealthy_days': by_year.sum().astype(int)})
    all_years = sorted(daily['year'].unique())
    return result.reindex(all_years, fill_value=0)


def site_event_summary(readings: pd.DataFrame, start: str,
                       end: str) -> pd.DataFrame:
    """
    Takes the cleaned monitor-level readings and a start and end date
    (inclusive, 'YYYY-MM-DD') and returns one row per monitoring site
    that reported during that window, with its latitude, longitude,
    number of days reported, mean PM2.5, highest PM2.5 and number of
    unhealthy days, sorted from the highest mean to the lowest.
    """
    in_window = readings[(readings['date'] >= start) &
                         (readings['date'] <= end)].copy()
    in_window['unhealthy'] = in_window['Arithmetic Mean'] >= UNHEALTHY_PM25
    sites = in_window.groupby('Local Site Name').agg(
        latitude=('Latitude', 'first'),
        longitude=('Longitude', 'first'),
        days=('date', 'nunique'),
        mean_pm25=('Arithmetic Mean', 'mean'),
        max_pm25=('Arithmetic Mean', 'max'),
        unhealthy_days=('unhealthy', 'sum'))
    return sites.sort_values('mean_pm25', ascending=False)


def site_comparison_test(readings: pd.DataFrame, start: str,
                         end: str) -> dict:
    """
    Takes the cleaned monitor-level readings and a date window and tests
    whether the monitors that reported on every day of the window had
    different PM2.5 levels. Because every monitor saw the same days, the
    days act as blocks and a Friedman test is used. Returns the number
    of sites and days compared, the test statistic and p-value, and
    Kendall's W (0 means the sites rank in no consistent order across
    days, 1 means they rank in the same order every day).
    """
    in_window = readings[(readings['date'] >= start) &
                         (readings['date'] <= end)]
    table = in_window.pivot_table(index='date', columns='Local Site Name',
                                  values='Arithmetic Mean', aggfunc='mean')
    table = table.dropna(axis=1)
    friedman = stats.friedmanchisquare(*[table[site]
                                         for site in table.columns])
    n_days, n_sites = table.shape
    kendall_w = friedman.statistic / (n_days * (n_sites - 1))
    return {'sites': n_sites, 'days': n_days,
            'friedman_stat': friedman.statistic,
            'friedman_p': friedman.pvalue, 'kendall_w': kendall_w}


def plot_unhealthy_share(counts: pd.DataFrame, path: str) -> None:
    """
    Takes the fire season counts and saves a two-panel figure: the
    number of unhealthy July to October days per year, and the same days
    as a share of the monitored days. Low-coverage years are marked.
    """
    fig, [ax1, ax2] = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for ax in [ax1, ax2]:
        ax.axvspan(min(LOW_COVERAGE_YEARS) - 0.5,
                   max(LOW_COVERAGE_YEARS) + 0.5, color='#dddddd',
                   label='Low monitoring coverage (2006-2010)')
    ax1.bar(counts.index, counts['unhealthy_days'], color='#c0504d')
    ax1.set_ylabel('Unhealthy days')
    ax1.set_title('Unhealthy July-October days per year in King County')
    ax1.legend(loc='upper left')
    ax2.bar(counts.index, counts['unhealthy_share'] * 100, color='#c0504d')
    ax2.set_ylabel('% of monitored days')
    ax2.set_xlabel('Year')
    ax2.set_title('Unhealthy days as a share of monitored July-October days')
    plt.savefig(path, bbox_inches='tight')
    plt.close(fig)


def plot_three_dimensions(summer: pd.DataFrame, path: str) -> None:
    """
    Takes the summer days DataFrame and saves a figure with the share of
    summer days above each PM2.5 level for both periods (a survival
    curve on a log scale). The left side of the curve shows typical air
    and the right side shows how severe the worst days get.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    levels = np.linspace(0, summer['mean_pm25'].max(), 400)
    for period, group in summer.groupby('period'):
        values = group['mean_pm25'].to_numpy()
        share = [(values >= level).mean() * 100 for level in levels]
        ax.plot(levels, share, label=period, linewidth=2)
    ax.axvline(UNHEALTHY_PM25, color='gray', linestyle='--')
    ax.text(UNHEALTHY_PM25 + 1, 40, 'Unhealthy for\nsensitive groups',
            color='gray')
    ax.set_yscale('log')
    ax.set_xlabel('County daily mean PM2.5 (ug/m3)')
    ax.set_ylabel('% of summer days at or above this level')
    ax.set_title('How often summer days reach each PM2.5 level')
    ax.legend(title='Period')
    plt.savefig(path, bbox_inches='tight')
    plt.close(fig)


def plot_yearly_summer(summer: pd.DataFrame, path: str) -> None:
    """
    Takes the summer days DataFrame and saves a plot of each summer's
    median and mean county PM2.5, colored by period. The gap between the
    two lines in a year shows how much that summer's smoke days pulled
    the average up.
    """
    yearly = summer.groupby(['year', 'period'])['mean_pm25'].agg(
        ['median', 'mean']).reset_index()
    long = yearly.melt(id_vars=['year', 'period'], var_name='statistic',
                       value_name='pm25')
    grid = sns.relplot(data=long, x='year', y='pm25', hue='period',
                       style='statistic', kind='line', markers=True,
                       height=4.5, aspect=1.8)
    grid.set_axis_labels('Year', 'July-September PM2.5 (ug/m3)')
    grid.figure.suptitle('Median and mean summer PM2.5 each year', y=1.03)
    plt.savefig(path, bbox_inches='tight')
    plt.close('all')


def smoke_calendar(daily: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the daily county DataFrame and returns a table with one row per
    year and one column per day from July 1 to October 31 (labeled by
    month and day, like '09-15'), holding the highest monitor's PM2.5 for
    that day. Days with no reading are left missing.
    """
    fire = daily[daily['month'].isin(FIRE_MONTHS)].copy()
    fire['day'] = fire.index.strftime('%m-%d')
    return fire.pivot_table(index='year', columns='day', values='max_pm25')


def plot_smoke_calendar(calendar: pd.DataFrame, path: str) -> None:
    """
    Takes the smoke calendar table and saves a heatmap with one row per
    year and one column per day from July to October, colored by the
    highest monitor's PM2.5. Missing days are gray and the box marks
    September 15 to 30, the two weeks before autumn quarter.
    """
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.set_facecolor('#bbbbbb')
    sns.heatmap(calendar, ax=ax, cmap='YlOrRd', vmin=0, vmax=100,
                cbar_kws={'label': 'Highest monitor PM2.5 (ug/m3), '
                                   'capped at 100'})
    days = list(calendar.columns)
    ticks = [days.index(day) for day in days if day.endswith('-01')]
    ax.set_xticks([tick + 0.5 for tick in ticks])
    ax.set_xticklabels(['Jul 1', 'Aug 1', 'Sep 1', 'Oct 1'], rotation=0)
    start = days.index('09-15')
    ax.add_patch(plt.Rectangle((start, 0), 16, len(calendar), fill=False,
                               edgecolor='#1f4e79', linewidth=2))
    ax.text(start + 8, -0.6, 'Sep 15-30', ha='center', color='#1f4e79')
    ax.set_xlabel('Day of the year')
    ax.set_ylabel('Year')
    ax.set_title('Daily PM2.5 from July to October, 2000-2025 '
                 '(gray = no reading)', pad=18)
    plt.savefig(path, bbox_inches='tight')
    plt.close(fig)


def plot_site_event(sites: pd.DataFrame, path: str) -> None:
    """
    Takes the site event summary and saves a horizontal bar plot of the
    mean PM2.5 at each monitoring site, with the highest single day
    marked.
    """
    ordered = sites.sort_values('mean_pm25')
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(ordered.index, ordered['mean_pm25'], color='#9bbb59',
            label='Mean over the window')
    ax.scatter(ordered['max_pm25'], ordered.index, color='#c0504d',
               zorder=3, label='Highest single day')
    ax.axvline(UNHEALTHY_PM25, color='gray', linestyle='--')
    ax.set_xlabel('PM2.5 (ug/m3)')
    ax.set_title('PM2.5 at each King County monitor, September 8-21, 2020')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2)
    plt.savefig(path, bbox_inches='tight')
    plt.close(fig)


def make_event_map(readings: pd.DataFrame, start: str, end: str,
                   path: str) -> None:
    """
    Takes the cleaned monitor-level readings and a date window and saves
    an interactive Plotly map to an HTML file. Each dot is a monitoring
    site, sized and colored by that day's PM2.5, with a slider to step
    through the days. Hovering shows the site name and exact value.
    """
    in_window = readings[(readings['date'] >= start) &
                         (readings['date'] <= end)].copy()
    in_window = in_window.groupby(['date', 'Local Site Name'],
                                  as_index=False).agg(
        latitude=('Latitude', 'first'), longitude=('Longitude', 'first'),
        pm25=('Arithmetic Mean', 'mean'))
    in_window['day'] = in_window['date'].dt.strftime('%b %d')
    in_window['size'] = in_window['pm25'].clip(lower=15)
    if hasattr(px, 'scatter_map'):
        make_map = px.scatter_map
        style = {'map_style': 'carto-positron'}
    else:
        make_map = px.scatter_mapbox
        style = {'mapbox_style': 'carto-positron'}
    fig = make_map(in_window, lat='latitude', lon='longitude',
                   color='pm25', size='size', animation_frame='day',
                   hover_name='Local Site Name',
                   hover_data={'pm25': ':.1f', 'size': False,
                               'latitude': False, 'longitude': False},
                   color_continuous_scale='YlOrRd', range_color=[0, 200],
                   size_max=30, zoom=9.4, center={'lat': 47.5,
                                                  'lon': -122.3},
                   labels={'pm25': 'PM2.5 (ug/m3)'},
                   title='King County PM2.5 by monitor, '
                         'September 2020 smoke event',
                   **style)
    fig.write_html(path)


def format_dict(result: dict) -> str:
    """
    Returns the given dict of results as one line of 'name = value'
    pairs, with floats rounded to 4 significant digits.
    """
    parts = []
    for name, value in result.items():
        if isinstance(value, (float, np.floating)):
            value = f'{value:.4g}'
        parts.append(f'{name} = {value}')
    return ', '.join(parts)


def report(lines: list[str], text: str = '') -> None:
    """
    Prints the given text and also adds it to lines, so everything that
    is printed can be saved to the results file at the end.
    """
    print(text)
    lines.append(str(text))


def main():
    os.makedirs(FIGURE_FOLDER, exist_ok=True)
    readings = load_readings(air_quality.DATA_FOLDER, air_quality.CLEAN_FILE)
    daily = air_quality.daily_county(readings)
    daily['period'] = daily['year'].apply(air_quality.period_label)
    lines = []

    # Research question 1: frequency of fire-season unhealthy days
    counts = fire_season_counts(daily)
    report(lines, 'RQ1: July-October unhealthy days per year')
    report(lines, counts.to_string())
    report(lines, 'Trend in counts: ' +
           format_dict(trend_test(counts['unhealthy_days'])))
    report(lines, 'Trend in share of monitored days: ' +
           format_dict(trend_test(counts['unhealthy_share'])))
    kept = counts[~counts.index.isin(LOW_COVERAGE_YEARS)]
    report(lines, 'Trend in counts without 2006-2010: ' +
           format_dict(trend_test(kept['unhealthy_days'])))
    report(lines, 'Trend in share without 2006-2010: ' +
           format_dict(trend_test(kept['unhealthy_share'])))
    counts['period'] = [air_quality.period_label(year)
                        for year in counts.index]
    for column in ['unhealthy_days', 'unhealthy_share']:
        report(lines, f'Yearly {column} by period: ' + format_dict(
            compare_periods(counts[counts['period'] == '2000-2014'][column],
                            counts[counts['period'] == '2015-2025'][column])))
    plot_unhealthy_share(counts, os.path.join(FIGURE_FOLDER,
                                              'unhealthy_share.png'))
    report(lines)

    # Research question 2: when is the bad air season
    means = air_quality.monthly_means(daily)
    report(lines, 'RQ2: two worst months in each period')
    report(lines, worst_months(means).to_string())
    report(lines, 'Unhealthy days by month and period')
    report(lines, air_quality.unhealthy_days_by_month(daily).to_string())
    air_quality.plot_monthly_means(means, os.path.join(FIGURE_FOLDER,
                                                       'monthly_pm25.png'))
    report(lines)

    # Research question 3: are recent summers smokier
    summer = air_quality.summer_days(daily)
    early = summer[summer['period'] == '2000-2014']
    late = summer[summer['period'] == '2015-2025']
    report(lines, 'RQ3: daily July-September PM2.5 by period')
    report(lines, 'Daily values: ' + format_dict(
        compare_periods(early['mean_pm25'], late['mean_pm25'])))
    yearly_means = summer.groupby(['year', 'period'])['mean_pm25'].mean()
    yearly_means = yearly_means.reset_index()
    yearly_medians = summer.groupby(['year', 'period'])['mean_pm25'].median()
    yearly_medians = yearly_medians.reset_index()
    for name, yearly in [('means', yearly_means),
                         ('medians', yearly_medians)]:
        report(lines, f'Yearly summer {name}: ' + format_dict(
            compare_periods(
                yearly[yearly['period'] == '2000-2014']['mean_pm25'],
                yearly[yearly['period'] == '2015-2025']['mean_pm25'])))
    for name, statistic in [('mean', np.mean), ('median', np.median)]:
        report(lines, f'Year bootstrap for the {name}: ' + format_dict(
            year_bootstrap(summer, 'mean_pm25', statistic)))
    without_low = summer[~summer['year'].isin(LOW_COVERAGE_YEARS)]
    report(lines, 'Daily values without 2006-2010: ' + format_dict(
        compare_periods(
            without_low[without_low['period'] == '2000-2014']['mean_pm25'],
            without_low[without_low['period'] == '2015-2025']['mean_pm25'])))
    report(lines, 'Three dimensions of summer air quality')
    report(lines, three_dimensions(summer).T.to_string())
    plot_three_dimensions(summer, os.path.join(FIGURE_FOLDER,
                                               'summer_exceedance.png'))
    plot_yearly_summer(summer, os.path.join(FIGURE_FOLDER,
                                            'yearly_summer.png'))
    report(lines)

    # Research question 4: start of the school year and sites
    late_sept = late_september_days(daily)
    report(lines, 'RQ4: unhealthy days from September 15 to 30')
    report(lines, late_sept[late_sept['unhealthy_days'] > 0].to_string())
    report(lines, 'Total late September unhealthy days: ' +
           str(late_sept['unhealthy_days'].sum()))
    sites = site_event_summary(readings, '2020-09-08', '2020-09-21')
    report(lines, 'Sites during September 8-21, 2020')
    report(lines, sites.to_string())
    report(lines, 'Site comparison: ' + format_dict(
        site_comparison_test(readings, '2020-09-08', '2020-09-21')))
    plot_smoke_calendar(smoke_calendar(daily),
                        os.path.join(FIGURE_FOLDER, 'smoke_calendar.png'))
    plot_site_event(sites, os.path.join(FIGURE_FOLDER, 'sites_2020.png'))
    make_event_map(readings, '2020-09-08', '2020-09-21',
                   os.path.join(FIGURE_FOLDER, 'smoke_map_2020.html'))

    with open(RESULTS_FILE, 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
