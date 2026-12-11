"""
David Hodack
CSE 163 Final Project

Exploratory data analysis of the NASA Exoplanet Archive pscomppars table.
Prints the dataset size, missing data, and summaries, builds the sample for
each research question, and saves the EDA figures to the figures folder.
"""

import os
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

URL = ('https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query='
       'select+*+from+pscomppars&format=csv')
FILE = 'pscomppars.csv'
FIGS = 'figures'

QUANT = ['pl_bmasse', 'pl_rade', 'pl_insol', 'pl_orbper', 'pl_orbeccen',
         'st_rad', 'st_logg', 'st_teff', 'st_mass', 'st_met', 'st_age',
         'sy_pnum']
CATEG = ['pl_bmassprov', 'discoverymethod', 'tran_flag']
ERRS = ['pl_bmasseerr1', 'pl_radeerr1', 'pl_orbeccenerr1']
COLS = ['pl_name', 'hostname'] + QUANT + CATEG + ERRS

MASS_BINS = [10, 30, 80, 150]
PER_BINS = [1, 5, 20, 100, np.inf]
PER_LABELS = ['1-5', '5-20', '20-100', '>100']


def load(path: str = FILE) -> pd.DataFrame:
    """
    Takes the path of the pscomppars csv, downloading it first if it is not
    there yet, and returns the full table as a DataFrame.
    """
    if not os.path.exists(path):
        urllib.request.urlretrieve(URL, path)
    return pd.read_csv(path, low_memory=False)


def missing(df: pd.DataFrame) -> pd.Series:
    """
    Takes the table and returns the percent of rows missing in each column
    of interest, largest first.
    """
    return (df[COLS].isna().mean() * 100).sort_values(ascending=False)


def add_logs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the table and returns a copy with base-10 log columns for planet
    mass, radius, insolation, and host age. Values of zero or less become
    NaN.
    """
    df = df.copy()
    for col in ['pl_bmasse', 'pl_rade', 'pl_insol', 'st_age']:
        df['log_' + col] = np.log10(df[col].where(df[col] > 0))
    return df


def measured(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the table and returns the rows whose mass was measured rather than
    estimated from the planet's radius.
    """
    return df[df['pl_bmassprov'].isin(['Mass', 'Msini'])]


def rq1(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns the RQ1 sample: transiting giants (95-4000 Earth masses) with a
    measured mass, radius uncertainty under 8%, and insolation of at least
    150 times Earth's. Adds the two evolved-host flags.
    """
    df = measured(df)
    df = df[(df['tran_flag'] == 1)
            & df['pl_bmasse'].between(95, 4000)
            & (df['pl_radeerr1'] / df['pl_rade'] < 0.08)
            & (df['pl_insol'] >= 150)].copy()
    df['evolved_rad'] = df['st_rad'] > 1.6
    df['evolved_logg'] = df['st_logg'] < 3.9
    return df


def rq2(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """
    Returns the RQ2 sample: transiting planets of 10-150 Earth masses with a
    measured mass and radius uncertainty under 10%, keeping one randomly
    chosen planet per host. Adds a mass_bin column.
    """
    df = measured(df)
    df = df[(df['tran_flag'] == 1)
            & (df['pl_radeerr1'] / df['pl_rade'] < 0.10)
            & df['pl_bmasse'].between(MASS_BINS[0], MASS_BINS[-1])]
    df = df.groupby('hostname').sample(n=1, random_state=seed).copy()
    df['mass_bin'] = pd.cut(df['pl_bmasse'], MASS_BINS,
                            labels=['10-30', '30-80', '80-150'],
                            include_lowest=True)
    return df


def rq3(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns the RQ3 sample: planets with a nonzero eccentricity that has a
    reported uncertainty and a period of at least 1 day. Adds the system
    type (single or multi) and the period bin.
    """
    df = df[(df['pl_orbeccen'] > 0) & df['pl_orbeccenerr1'].notna()
            & (df['pl_orbper'] >= PER_BINS[0])].copy()
    df['system'] = np.where(df['sy_pnum'] == 1, 'single', 'multi')
    df['period_bin'] = pd.cut(df['pl_orbper'], PER_BINS, labels=PER_LABELS)
    return df


def save(name: str) -> None:
    """
    Takes a file name and saves the current figure to the figures folder.
    """
    os.makedirs(FIGS, exist_ok=True)
    plt.savefig(os.path.join(FIGS, name), bbox_inches='tight')
    plt.close('all')


def plot1(df: pd.DataFrame) -> None:
    """
    Saves a scatter plot of giant-planet radius against insolation, colored
    by whether the host star is evolved.
    """
    df = df.assign(Host=np.where(df['evolved_rad'], 'Evolved (R > 1.6 Rsun)',
                                 'Main sequence'))
    sns.relplot(data=df, x='pl_insol', y='pl_rade', hue='Host', alpha=0.7)
    plt.xscale('log')
    plt.xlabel('Insolation (Earth = 1)')
    plt.ylabel('Planet radius (Earth radii)')
    plt.title('Giant planet radius vs insolation')
    save('rq1_radius_insolation.png')


def plot2(df: pd.DataFrame) -> None:
    """
    Saves scatter plots of log radius against host metallicity with a
    linear fit, one panel per mass bin.
    """
    grid = sns.lmplot(data=df, x='st_met', y='log_pl_rade', col='mass_bin',
                      height=3.5)
    grid.set_axis_labels('Host metallicity [Fe/H] (dex)',
                         'log10 radius (Earth radii)')
    plt.suptitle('Planet radius vs host metallicity, by mass bin '
                 '(Earth masses)', y=1.05)
    save('rq2_radius_metallicity.png')


def plot3(df: pd.DataFrame) -> None:
    """
    Saves box plots of eccentricity in each period bin for single and
    multi-planet systems.
    """
    sns.catplot(data=df, x='period_bin', y='pl_orbeccen', hue='system',
                kind='box', order=PER_LABELS)
    plt.xlabel('Orbital period (days)')
    plt.ylabel('Eccentricity')
    plt.title('Eccentricity by period, single vs multi-planet systems')
    save('rq3_eccentricity_period.png')


def summarize(df: pd.DataFrame) -> None:
    """
    Prints the seven-number summary of each quantitative variable and the
    counts of each categorical variable.
    """
    print(df[QUANT].describe().drop('count').T.round(3).to_string())
    for col in CATEG:
        print()
        print(df[col].value_counts(dropna=False).to_string())


def main():
    raw = load()
    print('Rows, columns:', raw.shape)
    df = add_logs(raw[COLS])
    print('Unique host stars:', df['hostname'].nunique())

    print('\nPercent missing')
    print(missing(df).round(1).to_string())
    print('\nSummaries')
    summarize(df)

    s1 = rq1(df)
    print('\nRQ1 sample:', len(s1), 'planets')
    print('Evolved (st_rad > 1.6):', s1['evolved_rad'].sum())
    print('Evolved (st_logg < 3.9):', s1['evolved_logg'].sum())
    print('Max planets per host:', s1['hostname'].value_counts().max())

    s2 = rq2(df)
    print('\nRQ2 sample per mass bin (one planet per host)')
    print(s2['mass_bin'].value_counts(sort=False).to_string())
    low = s2[s2['mass_bin'] == '10-30']
    print('10-30 with all controls:', len(low.dropna(
        subset=['log_pl_insol', 'st_teff', 'st_met', 'log_st_age'])))

    s3 = rq3(df)
    print('\nRQ3 sample by period bin and system type')
    print(pd.crosstab(s3['period_bin'], s3['system']).to_string())
    print('Max planets per host:', s3['hostname'].value_counts().max())
    print('Eccentricity skew by group')
    print(s3.groupby(['period_bin', 'system'], observed=True)['pl_orbeccen']
          .skew().round(2).unstack().to_string())

    plot1(s1)
    plot2(s2)
    plot3(s3)


if __name__ == '__main__':
    main()
