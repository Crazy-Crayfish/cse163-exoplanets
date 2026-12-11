"""
David Hodack
CSE 163 Final Project

RQ1: Tests whether transiting giant planets around evolved host stars have
larger radii than planets of the same mass and insolation around
main-sequence stars.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf

import eda
import stats_utils

JUPITER_RAD = 11.209
N_RESAMPLES = 1000
SEED = 0
BASE_VARS = ['log_pl_bmasse', 'log_pl_insol']
CONTROLS = ['st_teff', 'st_mass', 'st_met']
EVOLVED_COLS = ['evolved_rad', 'evolved_logg']


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the RQ1 sample and returns a copy with a radius column giving the
    planet radius in Jupiter radii.
    """
    return df.assign(radius=df['pl_rade'] / JUPITER_RAD)


def get_terms(evolved_col: str | None = None,
              controls: bool = False) -> list[str]:
    """
    Takes the name of an evolved flag column (or None) and whether to
    include the stellar controls. Returns the predictors of the radius model.
    """
    terms = list(BASE_VARS)
    if evolved_col is not None:
        terms.append(evolved_col)
    if controls:
        terms.extend(CONTROLS)
    return terms


def fit_ols(df: pd.DataFrame, evolved_col: str, controls: bool) -> dict:
    """
    Takes the sample, the evolved flag column, and whether to include the
    stellar controls. Fits radius on the predictors with robust (HC3)
    errors and returns a dict with the evolved coefficient, its 95%
    confidence interval, its p-value, and the number of planets used.
    """
    terms = get_terms(evolved_col, controls)
    sub = df.dropna(subset=['radius'] + terms)
    sub = sub.assign(**{evolved_col: sub[evolved_col].astype(int)})
    fit = smf.ols('radius ~ ' + ' + '.join(terms), data=sub).fit(
        cov_type='HC3')
    low, high = fit.conf_int().loc[evolved_col]
    return {'coef': fit.params[evolved_col], 'ci_low': low, 'ci_high': high,
            'pvalue': fit.pvalues[evolved_col], 'n': int(fit.nobs)}


def evolved_coef(df: pd.DataFrame) -> float:
    """
    Takes the sample and returns the evolved_rad coefficient of the model
    without the stellar controls.
    """
    return fit_ols(df, 'evolved_rad', False)['coef']


def compute_residuals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the sample and returns the planets with all the model variables
    with a residual column from the model of radius on mass and insolation
    (without the evolved flag).
    """
    terms = get_terms()
    sub = df.dropna(subset=['radius'] + terms)
    fit = smf.ols('radius ~ ' + ' + '.join(terms), data=sub).fit()
    return sub.assign(residual=fit.resid)


def plot_residuals(df: pd.DataFrame) -> None:
    """
    Takes the planets with residuals and saves box plots of the residuals
    for main-sequence and evolved hosts.
    """
    df = df.assign(Host=np.where(df['evolved_rad'], 'Evolved (R > 1.6 Rsun)',
                                 'Main sequence'))
    order = ['Main sequence', 'Evolved (R > 1.6 Rsun)']
    plt.figure(figsize=(6, 4.5))
    sns.boxplot(data=df, x='Host', y='residual', order=order,
                showfliers=False)
    sns.stripplot(data=df, x='Host', y='residual', order=order,
                  color='black', alpha=0.3, size=3)
    plt.axhline(0, color='black', linestyle='--', linewidth=1)
    plt.xlabel('Host star group')
    plt.ylabel('Radius residual (Jupiter radii)')
    plt.title('Giant planet radius residuals by host evolutionary state')
    eda.save('rq1_evolved_residuals.png')


def run(df: pd.DataFrame) -> None:
    """
    Takes the cleaned exoplanet table, runs the RQ1 analysis, prints the
    results, and saves the residual figure.
    """
    sample = prepare(eda.rq1(df))
    print('RQ1 sample:', len(sample), 'planets,',
          sample['hostname'].nunique(), 'hosts')
    print('Evolved (st_rad > 1.6):', sample['evolved_rad'].sum())
    print('Evolved (st_logg < 3.9):', sample['evolved_logg'].sum())
    print()

    for col in EVOLVED_COLS:
        for controls in [False, True]:
            res = fit_ols(sample, col, controls)
            print(f"{col} controls={controls}: n = {res['n']}, "
                  f"coef = {res['coef']:.4f}, "
                  f"95% CI = [{res['ci_low']:.4f}, {res['ci_high']:.4f}], "
                  f"p = {res['pvalue']:.4g}")

    complete = sample.dropna(subset=['radius'] + get_terms('evolved_rad'))
    boot = stats_utils.bootstrap(complete, evolved_coef, N_RESAMPLES, SEED)
    low, high = stats_utils.ci(boot)
    perm_p = stats_utils.permutation(complete, 'evolved_rad', evolved_coef,
                                     N_RESAMPLES, SEED)
    print(f'\nHost bootstrap 95% CI (evolved_rad): [{low:.4f}, {high:.4f}]')
    print(f'Permutation p-value (evolved_rad): {perm_p:.4g}')

    resid = compute_residuals(sample)
    main_seq = resid.loc[~resid['evolved_rad'], 'residual']
    evolved = resid.loc[resid['evolved_rad'], 'residual']
    print('Residual median (main sequence vs evolved):',
          round(main_seq.median(), 4), 'vs', round(evolved.median(), 4))
    plot_residuals(resid)


def main():
    run(eda.add_logs(eda.load()[eda.COLS]))


if __name__ == '__main__':
    main()
