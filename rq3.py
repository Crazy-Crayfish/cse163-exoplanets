"""
David Hodack
CSE 163 Final Project

RQ3: For planets with measured eccentricities, at what orbital period do
single-planet systems start having more eccentric orbits than multi-planet
systems, and does that pattern hold for both giant and small planets?
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import eda

MAX_PERIOD = 100
GIANT_MASS = 30
PERIOD_BINS = ['1-5', '5-20', '20-100']
SIZES = ['giant', 'small']
FORMULA = 'pl_orbeccen ~ log_per * single'


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the RQ3 sample and keeps planets under 100 days with a known
    mass, adding log10 period, a single-system indicator, and planet size.
    """
    sub = df[(df['pl_orbper'] < MAX_PERIOD)
             & df['pl_bmasse'].notna()].copy()
    sub['log_per'] = np.log10(sub['pl_orbper'])
    sub['single'] = (sub['system'] == 'single').astype(int)
    sub['size'] = np.where(sub['pl_bmasse'] >= GIANT_MASS, 'giant', 'small')
    return sub


def bin_summary(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """
    Returns mean eccentricity, count, and standard error grouped by the
    given columns, with float values rounded to 3 significant figures.
    """
    grouped = df.groupby(group_cols, observed=True)['pl_orbeccen']
    table = grouped.agg(mean='mean', count='count', std='std')
    table['se'] = table['std'] / np.sqrt(table['count'])
    table = table[['mean', 'count', 'se']].copy()
    for col in ['mean', 'se']:
        table[col] = [float(f'{val:.3g}') for val in table[col]]
    return table


def transition(params: pd.Series, low: float = 0.0,
               high: float = np.log10(MAX_PERIOD)) -> float:
    """
    Returns the crossing period in days where single and multi eccentricities
    are equal, or NaN if the interaction is non-positive or out of range.
    """
    if params['log_per:single'] <= 0:
        return np.nan
    log_period = -params['single'] / params['log_per:single']
    if log_period < low or log_period > high:
        return np.nan
    return 10 ** log_period


def fit_crossing(df: pd.DataFrame) -> tuple[pd.Series, float]:
    """
    Fits plain OLS of eccentricity on log10 period, single, and their
    product, returning the coefficients and the crossing period in days.
    """
    params = smf.ols(FORMULA, data=df).fit().params
    return params, transition(params)


def plot_transition(summary: pd.DataFrame) -> None:
    """
    Saves a two-panel plot (giant and small planets) of mean eccentricity vs
    period bin for single and multi-planet systems with 1.96*SE error bars.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    x = np.arange(len(PERIOD_BINS))
    for ax, size in zip(axes, SIZES):
        for system, offset, color in [('single', -0.06, 'tab:blue'),
                                      ('multi', 0.06, 'tab:orange')]:
            sub = summary.loc[(size, slice(None), system), :]
            sub = sub.droplevel(['size', 'system']).reindex(PERIOD_BINS)
            ax.errorbar(x + offset, sub['mean'], yerr=1.96 * sub['se'],
                        fmt='o-', capsize=4, color=color,
                        label=system.capitalize())
        ax.set_xticks(x)
        ax.set_xticklabels(PERIOD_BINS)
        ax.set_xlabel('Orbital period (days)')
        ax.set_title(size.capitalize() + ' planets')
        ax.legend()
    axes[0].set_ylabel('Mean eccentricity')
    fig.suptitle('Mean eccentricity by period bin (1.96*SE bars)', y=1.02)
    eda.save('rq3_transition.png')


def run(df: pd.DataFrame) -> dict:
    """
    Runs the RQ3 analysis, prints the summary tables and crossing periods,
    saves the transition figure, and returns key results.
    """
    sample = prepare(eda.rq3(df))
    print('RQ3 sample (< 100 d, known mass):', len(sample), 'planets,',
          sample['hostname'].nunique(), 'hosts')
    giant_share = (sample['size'] == 'giant').groupby(sample['system']).mean()
    print('Giant share: single =', f"{giant_share['single']:.3g}",
          '| multi =', f"{giant_share['multi']:.3g}")

    pooled_table = bin_summary(sample, ['period_bin', 'system'])
    print('\nPooled eccentricity by period bin and system:')
    print(pooled_table.to_string())

    split_table = bin_summary(sample, ['size', 'period_bin', 'system'])
    print('\nEccentricity by planet size, period bin, and system:')
    print(split_table.to_string())

    print()
    crossings = {}
    for label, sub in [('pooled', sample),
                       ('giant', sample[sample['size'] == 'giant']),
                       ('small', sample[sample['size'] == 'small'])]:
        params, period = fit_crossing(sub)
        crossings[label] = period
        crossing_str = ('no crossing between 1 and 100 days'
                        if np.isnan(period) else f'{period:.3g} days')
        print(f"{label}: n = {len(sub)}, b_single = {params['single']:.3g}, "
              f"b_inter = {params['log_per:single']:.3g}, "
              f"crossing = {crossing_str}")

    plot_transition(split_table)
    return {'n': len(sample), 'crossings': crossings,
            'pooled_table': pooled_table, 'split_table': split_table}


def main():
    run(eda.add_logs(eda.load()[eda.COLS]))


if __name__ == '__main__':
    main()
