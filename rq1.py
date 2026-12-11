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

JUPITER_RAD = 11.209
BASE_VARS = ['log_pl_bmasse', 'log_pl_insol']
CONTROLS = ['st_teff', 'st_mass', 'st_met']
EVOLVED_COLS = ['evolved_rad', 'evolved_logg']


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the RQ1 sample and returns a copy with radius in Jupiter radii.
    """
    return df.assign(radius=df['pl_rade'] / JUPITER_RAD)


def get_terms(evolved_col: str | None = None,
              controls: bool = False) -> list[str]:
    """
    Returns predictor names for the radius model given an optional evolved
    flag column and whether to include stellar controls.
    """
    terms = list(BASE_VARS)
    if evolved_col is not None:
        terms.append(evolved_col)
    if controls:
        terms.extend(CONTROLS)
    return terms


def fit_ols(df: pd.DataFrame, evolved_col: str, controls: bool) -> dict:
    """
    Fits OLS of radius on mass, insolation, evolved flag, and optional host
    controls. Returns coef, 95% CI, p-value, and n.
    """
    terms = get_terms(evolved_col, controls)
    sub = df.dropna(subset=['radius'] + terms)
    sub = sub.assign(**{evolved_col: sub[evolved_col].astype(int)})
    fit = smf.ols('radius ~ ' + ' + '.join(terms), data=sub).fit()
    low, high = fit.conf_int().loc[evolved_col]
    return {'coef': fit.params[evolved_col], 'ci_low': low, 'ci_high': high,
            'pvalue': fit.pvalues[evolved_col], 'n': int(fit.nobs)}


def compute_residuals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns rows with complete base predictors and a residual column from OLS
    of radius on log mass and log insolation.
    """
    terms = get_terms()
    sub = df.dropna(subset=['radius'] + terms)
    fit = smf.ols('radius ~ ' + ' + '.join(terms), data=sub).fit()
    return sub.assign(residual=fit.resid)


def plot_residuals(df: pd.DataFrame) -> None:
    """
    Saves box plots of radius residuals for main-sequence and evolved hosts.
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


def run(df: pd.DataFrame) -> dict:
    """
    Runs the RQ1 OLS models, prints results, saves the residual figure, and
    returns a dict of the key numbers.
    """
    sample = prepare(eda.rq1(df))
    results = {'n': len(sample),
               'evolved_rad': int(sample['evolved_rad'].sum()),
               'evolved_logg': int(sample['evolved_logg'].sum())}
    print('RQ1 sample:', results['n'], 'planets,',
          sample['hostname'].nunique(), 'hosts')
    print('Evolved (st_rad > 1.6):', results['evolved_rad'])
    print('Evolved (st_logg < 3.9):', results['evolved_logg'])
    for col in EVOLVED_COLS:
        for controls in [False, True]:
            res = fit_ols(sample, col, controls)
            results[f'{col}_controls={controls}'] = res
            print(f"{col} controls={controls}: n = {res['n']}, "
                  f"coef = {res['coef']:.3g}, "
                  f"95% CI = [{res['ci_low']:.3g}, {res['ci_high']:.3g}], "
                  f"p = {res['pvalue']:.3g}")
    resid = compute_residuals(sample)
    summary = resid.groupby('evolved_rad')['residual'].agg(['mean', 'median'])
    results['residual_summary'] = summary
    print(f"Residual mean (main seq vs evolved): "
          f"{summary.loc[False, 'mean']:.3g} vs "
          f"{summary.loc[True, 'mean']:.3g}")
    print(f"Residual median (main seq vs evolved): "
          f"{summary.loc[False, 'median']:.3g} vs "
          f"{summary.loc[True, 'median']:.3g}")
    plot_residuals(resid)
    return results


def main():
    run(eda.add_logs(eda.load()[eda.COLS]))


if __name__ == '__main__':
    main()
