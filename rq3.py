"""
David Hodack
CSE 163 Final Project

RQ3: For planets with measured eccentricities, at what orbital period does
the eccentricity difference between single and multi-planet systems
disappear, and does that period depend on host star mass or temperature?
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

import eda
import stats_utils

FORMULA = 'pl_orbeccen ~ log_per * single + log_pl_bmasse'
MAX_PERIOD = 100
N_BOOT = 300
N_BOOT_SPLIT = 200


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the RQ3 sample and returns the planets with a known mass, with a
    log10 period column and a single column (1 for single-planet systems,
    0 for multi-planet systems).
    """
    df = df.dropna(subset=['log_pl_bmasse'])
    return df.assign(log_per=np.log10(df['pl_orbper']),
                     single=(df['system'] == 'single').astype(int))


def fit(df: pd.DataFrame) -> pd.Series:
    """
    Takes the prepared planets and returns the coefficients of the median
    quantile regression of eccentricity on period, system type, and mass.
    """
    return smf.quantreg(FORMULA, df).fit(q=0.5, max_iter=5000).params


def transition(params: pd.Series, low: float, high: float) -> float:
    """
    Takes the regression coefficients and the lowest and highest log10
    period in the data. Returns the period in days where the single minus
    multi difference is zero, or NaN if the difference does not grow with
    period or the zero is outside the data.
    """
    if params['log_per:single'] <= 0:
        return np.nan
    log_period = -params['single'] / params['log_per:single']
    if log_period < low or log_period > high:
        return np.nan
    return 10 ** log_period


def widens(params: pd.Series, high: float) -> bool:
    """
    Takes the regression coefficients and the highest log10 period in the
    data. Returns whether single-planet systems are more eccentric there and
    the difference grows with period.
    """
    diff = params['single'] + params['log_per:single'] * high
    return bool(diff > 0 and params['log_per:single'] > 0)


def transition_stat(df: pd.DataFrame) -> float:
    """
    Takes the prepared planets and returns the transition period of their
    regression.
    """
    return transition(fit(df), df['log_per'].min(), df['log_per'].max())


def bin_tests(df: pd.DataFrame) -> None:
    """
    Takes the RQ3 sample and prints, for each period bin, the sample size
    and median eccentricity of each system type and the Mann-Whitney p-value
    of the difference.
    """
    for label in eda.PER_LABELS:
        sub = df[df['period_bin'] == label]
        single = sub.loc[sub['system'] == 'single', 'pl_orbeccen']
        multi = sub.loc[sub['system'] == 'multi', 'pl_orbeccen']
        pval = stats.mannwhitneyu(single, multi,
                                  alternative='two-sided').pvalue
        print('Period', label, 'days: single n =', len(single), 'median',
              round(single.median(), 3), '| multi n =', len(multi), 'median',
              round(multi.median(), 3), '| p =', round(pval, 4))


def boot_transition(df: pd.DataFrame, n_resamples: int,
                    seed: int = 0) -> tuple[tuple[float, float], float]:
    """
    Takes the prepared planets, the number of resamples, and a seed.
    Bootstraps the transition period by host star and returns its 95%
    interval and the share of resamples with no transition.
    """
    res = stats_utils.bootstrap(df, transition_stat, n_resamples, seed)
    return stats_utils.ci(res), np.isnan(res).mean()


def split_fit(df: pd.DataFrame, col: str) -> dict:
    """
    Takes the prepared planets and a host star column. Splits the planets at
    the median of the column, prints the transition period and its interval
    for each half, and returns a dict from each half to the (period,
    interval) pair.
    """
    df = df.dropna(subset=[col])
    cut = df[col].median()
    print(col, 'median:', round(cut, 2))
    halves = {'low': df[df[col] <= cut], 'high': df[df[col] > cut]}
    results = {}
    for name, half in halves.items():
        params = fit(half)
        period = transition(params, half['log_per'].min(),
                            half['log_per'].max())
        interval, undefined = boot_transition(half, N_BOOT_SPLIT, seed=1)
        results[name] = (period, interval)
        print(col, name, '(n =', len(half), ') transition:', round(period, 1),
              'days, 95% CI', np.round(interval, 1), ', undefined in',
              round(undefined * 100), '% of resamples, widening:',
              widens(params, half['log_per'].max()))
    return results


def plot_fit(df: pd.DataFrame, params: pd.Series, period: float) -> None:
    """
    Takes the prepared planets, their regression coefficients, and the
    transition period. Saves a scatter plot of eccentricity against period
    with the fitted median line for each system type.
    """
    grid = np.linspace(df['log_per'].min(), df['log_per'].max(), 100)
    mass = df['log_pl_bmasse'].median()
    for name, color in [('single', 'tab:blue'), ('multi', 'tab:orange')]:
        sub = df[df['system'] == name]
        plt.scatter(sub['pl_orbper'], sub['pl_orbeccen'], s=8, alpha=0.4,
                    color=color, label=name.capitalize() + ' systems')
        one = int(name == 'single')
        pred = (params['Intercept'] + params['log_per'] * grid
                + params['single'] * one
                + params['log_per:single'] * grid * one
                + params['log_pl_bmasse'] * mass)
        plt.plot(10 ** grid, pred, color=color, linewidth=2)
    if not np.isnan(period):
        plt.axvline(period, color='black', linestyle='--',
                    label='Transition: ' + str(round(period)) + ' days')
    plt.xscale('log')
    plt.xlabel('Orbital period (days)')
    plt.ylabel('Eccentricity')
    plt.title('Eccentricity vs period with median fits (median planet mass)')
    plt.legend()
    eda.save('rq3_transition.png')


def plot_splits(results: dict) -> None:
    """
    Takes a dict from each host column to the results of split_fit and
    saves a plot of the transition period and interval of each half.
    """
    labels = []
    for name, halves in results.items():
        for half, (period, interval) in halves.items():
            labels.append(name + ' ' + half)
            if np.isnan(period):
                continue
            lower = max(period - interval[0], 0)
            upper = max(interval[1] - period, 0)
            plt.errorbar(period, len(labels) - 1, xerr=[[lower], [upper]],
                         fmt='o', color='tab:blue', capsize=4)
    plt.yticks(range(len(labels)), labels)
    plt.xscale('log')
    plt.xlabel('Transition period (days)')
    plt.title('Transition period by host star half (95% bootstrap CI)')
    eda.save('rq3_host_splits.png')


def run(df: pd.DataFrame) -> None:
    """
    Takes the cleaned exoplanet table, runs the RQ3 analysis, prints the
    results, and saves the figures.
    """
    sample = eda.rq3(df)
    print('RQ3 sample:', len(sample), 'planets')
    bin_tests(sample)

    sample = prepare(sample)
    sample = sample[sample['pl_orbper'] < MAX_PERIOD]
    print('\nUnder', MAX_PERIOD, 'days with planet mass:', len(sample),
          'planets,', sample['hostname'].nunique(), 'hosts')
    params = fit(sample)
    print(params.round(3).to_string())
    low, high = sample['log_per'].min(), sample['log_per'].max()
    period = transition(params, low, high)
    print('Transition period (days):', round(period, 2), '| data range',
          round(10 ** low, 1), 'to', round(10 ** high))
    print('Difference grows with period and crosses zero in range:',
          widens(params, high) and not np.isnan(period))

    interval, undefined = boot_transition(sample, N_BOOT)
    print('Bootstrap 95% CI:', np.round(interval, 1), '| undefined or out of '
          'range in', round(undefined * 100), '% of resamples')

    results = {}
    for col in ['st_mass', 'st_teff']:
        print()
        results[col] = split_fit(sample, col)

    plot_fit(sample, params, period)
    plot_splits(results)


def main():
    run(eda.add_logs(eda.load()[eda.COLS]))


if __name__ == '__main__':
    main()
