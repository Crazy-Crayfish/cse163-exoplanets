"""
David Hodack
CSE 163 Final Project

RQ2: Tests whether transiting Neptune-mass planets (10-30 Earth masses)
around metal-rich stars are larger at fixed mass, insolation, host
temperature, and host age, and whether the effect disappears for heavier
planets (30-80 and 80-150 Earth masses).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import odr
import statsmodels.formula.api as smf
from statsmodels.regression.linear_model import RegressionResultsWrapper

import eda
import stats_utils

BINS = ['10-30', '30-80', '80-150']
CONTROLS = ['log_pl_bmasse', 'log_pl_insol', 'st_teff', 'log_st_age']
PREDICTORS = ['log_pl_bmasse', 'log_pl_insol', 'st_teff', 'st_met',
              'log_st_age']
MODEL_COLS = ['log_pl_rade'] + PREDICTORS + ['discoverymethod']
N_DRAWS = 100
TINY_SCALE = 1e-6


def build_formula(df: pd.DataFrame, include_met: bool = True) -> str:
    """
    Takes the planets of one mass bin and whether to include host
    metallicity. Returns the formula for log planet radius, which includes
    the discovery method only if the planets have more than one.
    """
    terms = list(PREDICTORS) if include_met else list(CONTROLS)
    if df['discoverymethod'].nunique() > 1:
        terms.append('C(discoverymethod)')
    return 'log_pl_rade ~ ' + ' + '.join(terms)


def fit_bin(df: pd.DataFrame) -> RegressionResultsWrapper:
    """
    Takes the planets of one mass bin and returns the OLS fit of log radius
    with robust (HC3) errors, using the planets with all the model variables.
    """
    sub = df.dropna(subset=MODEL_COLS)
    return smf.ols(build_formula(sub), data=sub).fit(cov_type='HC3')


def partial_residuals(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """
    Takes the planets of one mass bin and returns their host metallicity and
    the residuals of log radius from the model without metallicity.
    """
    sub = df.dropna(subset=MODEL_COLS)
    fit = smf.ols(build_formula(sub, include_met=False), data=sub).fit()
    return sub['st_met'], fit.resid


def draw_slopes(df: pd.DataFrame) -> dict:
    """
    Takes the cleaned exoplanet table and repeats the fit of each mass bin
    on N_DRAWS different one-planet-per-host samples. Returns a dict from
    each mass bin to the array of metallicity slopes.
    """
    slopes = {mass_bin: [] for mass_bin in BINS}
    for seed in range(N_DRAWS):
        sample = eda.rq2(df, seed=seed)
        for mass_bin in BINS:
            fit = fit_bin(sample[sample['mass_bin'] == mass_bin])
            slopes[mass_bin].append(fit.params['st_met'])
    return {mass_bin: np.array(vals) for mass_bin, vals in slopes.items()}


def odr_linear(beta: np.ndarray, preds: np.ndarray) -> np.ndarray:
    """
    Takes the intercept and slopes beta and the predictors (one row each)
    and returns the predicted values of the linear model.
    """
    return beta[0] + np.dot(beta[1:], preds)


def odr_errors(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Takes the planets and returns the uncertainties of the predictors (one
    row each) and of log radius. Only log mass and log radius have real
    uncertainties; the other predictors get a tiny one.
    """
    ln10 = np.log(10)
    errs = np.vstack([np.full(len(df), TINY_SCALE * df[col].std())
                      for col in PREDICTORS])
    errs[0] = df['pl_bmasseerr1'] / (df['pl_bmasse'] * ln10)
    radius_err = (df['pl_radeerr1'] / (df['pl_rade'] * ln10)).to_numpy()
    return errs, radius_err


def fit_odr(df: pd.DataFrame) -> tuple[odr.Output, int]:
    """
    Takes the planets of one mass bin and fits orthogonal distance
    regression of log radius on the predictors. Returns the fit and the
    number of planets used.
    """
    cols = ['log_pl_rade'] + PREDICTORS + ['pl_bmasseerr1', 'pl_radeerr1',
                                           'pl_bmasse', 'pl_rade']
    sub = df.dropna(subset=cols)
    start = smf.ols('log_pl_rade ~ ' + ' + '.join(PREDICTORS),
                    data=sub).fit().params.values
    preds_err, radius_err = odr_errors(sub)
    data = odr.RealData(sub[PREDICTORS].to_numpy().T,
                        sub['log_pl_rade'].to_numpy(),
                        sx=preds_err, sy=radius_err)
    return odr.ODR(data, odr.Model(odr_linear), beta0=start).run(), len(sub)


def plot_partial_residuals(sample: pd.DataFrame) -> None:
    """
    Takes the RQ2 sample and saves plots of the partial residuals of log
    radius against host metallicity for each mass bin.
    """
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, mass_bin in zip(axes, BINS):
        met, resid = partial_residuals(sample[sample['mass_bin'] == mass_bin])
        sns.regplot(x=met, y=resid, ax=ax, scatter_kws={'alpha': 0.6, 's': 25},
                    line_kws={'color': 'tab:red'})
        ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
        ax.set_title(f'{mass_bin} Earth masses (n={len(met)})')
        ax.set_xlabel('Host metallicity [Fe/H] (dex)')
        ax.set_ylabel('')
    axes[0].set_ylabel('Partial residual of log10 radius (Earth radii)')
    fig.suptitle('Partial residual of log planet radius vs host metallicity',
                 y=1.02)
    eda.save('rq2_metallicity_effect.png')


def run(df: pd.DataFrame) -> None:
    """
    Takes the cleaned exoplanet table, runs the RQ2 analysis, prints the
    results, and saves the partial residual figure.
    """
    sample = eda.rq2(df, seed=0)
    print('RQ2 sample (seed=0):', len(sample), 'planets')

    print('\nOLS with robust errors (seed=0)')
    for mass_bin in BINS:
        fit = fit_bin(sample[sample['mass_bin'] == mass_bin])
        low, high = fit.conf_int().loc['st_met']
        print(f"{mass_bin}: n={int(fit.nobs)}, "
              f"st_met={fit.params['st_met']:.4f}, "
              f"95% CI=[{low:.4f}, {high:.4f}], "
              f"p={fit.pvalues['st_met']:.4g}")

    print(f'\nRepeated one-planet-per-host draws ({N_DRAWS} seeds)')
    slopes = draw_slopes(df)
    for mass_bin in BINS:
        low, high = stats_utils.ci(slopes[mass_bin])
        print(f'{mass_bin}: median={np.median(slopes[mass_bin]):.4f}, '
              f'2.5-97.5%=[{low:.4f}, {high:.4f}], '
              f'frac_pos={np.mean(slopes[mass_bin] > 0):.2f}')

    out, n_odr = fit_odr(sample[sample['mass_bin'] == '10-30'])
    met = 1 + PREDICTORS.index('st_met')
    print('\nODR fit for 10-30 Earth masses (seed=0)')
    print(f'n={n_odr}, st_met={out.beta[met]:.4f}, SE={out.sd_beta[met]:.4f}')

    plot_partial_residuals(sample)


def main():
    run(eda.add_logs(eda.load()[eda.COLS]))


if __name__ == '__main__':
    main()
