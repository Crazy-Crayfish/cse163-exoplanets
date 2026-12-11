"""
David Hodack
CSE 163 Final Project

RQ2: Tests whether, in each mass bin (10-30, 30-80, 80-150 Earth masses),
host metallicity is linked to transiting planet radius at fixed mass and
insolation.
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf

import eda

BINS = ['10-30', '30-80', '80-150']
CONTROLS = ['log_pl_bmasse', 'log_pl_insol']
PREDICTORS = CONTROLS + ['st_met']
MODEL_COLS = ['log_pl_rade'] + PREDICTORS
MAX_MASS_ERR = 0.2


def build_formula(include_met: bool = True) -> str:
    """
    Returns the OLS formula for log planet radius on log mass and log
    insolation, with or without host metallicity.
    """
    terms = PREDICTORS if include_met else CONTROLS
    return 'log_pl_rade ~ ' + ' + '.join(terms)


def fit_bin(df: pd.DataFrame) -> dict:
    """
    Fits plain OLS of log planet radius on log mass, log insolation, and
    host metallicity for one group of planets. Returns a dict with the
    metallicity coefficient, 95% confidence interval, p-value, and n.
    """
    sub = df.dropna(subset=MODEL_COLS)
    fit = smf.ols(build_formula(), data=sub).fit()
    low, high = fit.conf_int().loc['st_met']
    return {'coef': fit.params['st_met'], 'ci_low': low, 'ci_high': high,
            'pvalue': fit.pvalues['st_met'], 'n': int(fit.nobs)}


def precise_mass(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns the rows whose reported mass uncertainty is under 20% of the
    planet mass.
    """
    return df[df['pl_bmasseerr1'] / df['pl_bmasse'] < MAX_MASS_ERR]


def partial_residuals(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """
    Returns host metallicity and log-radius residuals from the OLS model
    controlling for log mass and log insolation without metallicity.
    """
    sub = df.dropna(subset=MODEL_COLS)
    fit = smf.ols(build_formula(include_met=False), data=sub).fit()
    return sub['st_met'], fit.resid


def plot_partial_residuals(sample: pd.DataFrame) -> None:
    """
    Saves scatter and trend plots of partial residuals of log planet radius
    against host metallicity for each mass bin.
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


def format_result(label: str, res: dict) -> str:
    """
    Formats one regression result dict as a short readable line rounded to
    3 significant figures.
    """
    return (f"{label}: st_met={res['coef']:.3g}, "
            f"95% CI=[{res['ci_low']:.3g}, {res['ci_high']:.3g}], "
            f"p={res['pvalue']:.3g}, n={res['n']}")


def run(df: pd.DataFrame) -> dict:
    """
    Runs the RQ2 analysis on the cleaned exoplanet table, prints the
    results, saves the partial-residual figure, and returns key numbers.
    """
    sample = eda.rq2(df)
    print('RQ2 sample (seed=0):', len(sample), 'planets')

    results = {}
    print('\nOLS by mass bin')
    for mass_bin in BINS:
        res = fit_bin(sample[sample['mass_bin'] == mass_bin])
        results[mass_bin] = res
        print(format_result(mass_bin, res))

    low_precise = precise_mass(sample[sample['mass_bin'] == '10-30'])
    precise_res = fit_bin(low_precise)
    results['10-30_precise'] = precise_res
    print('\n10-30 mass error < 20% check')
    print(format_result('10-30 (<20% err)', precise_res))

    plot_partial_residuals(sample)
    return results


def main():
    run(eda.add_logs(eda.load()[eda.COLS]))


if __name__ == '__main__':
    main()
