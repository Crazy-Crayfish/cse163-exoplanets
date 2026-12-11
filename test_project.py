"""
David Hodack
CSE 163 Final Project

Tests the helper functions of eda.py, rq1.py, rq2.py, and rq3.py on small
DataFrames where the correct answer is known by hand.
"""

import math

import numpy as np
import pandas as pd

import eda
import rq1
import rq2
import rq3


def planets() -> pd.DataFrame:
    """
    Returns a small DataFrame with every column eda.py uses. Each row is
    built to pass or fail specific filters.
    """
    rows = [
        # name, host, mass, radius, insol, period, ecc, st_rad, logg,
        # mass provenance, transits, n planets, radius err, ecc err
        ['a b', 'a', 300, 14, 500, 3, 0.10, 2.0, 3.8, 'Mass', 1, 1,
         0.5, 0.02],
        ['b b', 'b', 300, 14, 500, 3, 0.00, 1.0, 4.4, 'Mass', 1, 2,
         0.5, 0.02],
        ['b c', 'b', 20, 4, 50, 12, 0.05, 1.0, 4.4, 'Msini', 1, 2,
         0.2, np.nan],
        ['c b', 'c', 20, 4, 50, 150, 0.30, 1.0, 4.4, 'M-R relationship', 1,
         1, 0.2, 0.05],
        ['d b', 'd', 300, 14, 100, 0.5, 0.20, 1.0, 4.4, 'Mass', 1, 1,
         2.0, 0.05],
        ['e b', 'e', 25, 3, 50, 40, 0.15, 1.0, 4.4, 'Mass', 0, 1,
         0.1, 0.05],
    ]
    cols = ['pl_name', 'hostname', 'pl_bmasse', 'pl_rade', 'pl_insol',
            'pl_orbper', 'pl_orbeccen', 'st_rad', 'st_logg', 'pl_bmassprov',
            'tran_flag', 'sy_pnum', 'pl_radeerr1', 'pl_orbeccenerr1']
    df = pd.DataFrame(rows, columns=cols)
    for col in eda.COLS:
        if col not in df.columns:
            df[col] = 1.0
    return df


def test_missing() -> None:
    """
    Tests the function eda.missing.
    """
    res = eda.missing(planets())
    assert math.isclose(res['pl_orbeccenerr1'], 100 / 6)
    assert res['pl_rade'] == 0
    assert res.index[0] == 'pl_orbeccenerr1'


def test_add_logs() -> None:
    """
    Tests the function eda.add_logs.
    """
    df = planets()
    res = eda.add_logs(df)
    assert res.loc[0, 'log_pl_insol'] == np.log10(500)
    assert 'log_pl_insol' not in df.columns


def test_measured() -> None:
    """
    Tests the function eda.measured.
    """
    res = eda.measured(planets())
    assert list(res['pl_name']) == ['a b', 'b b', 'b c', 'd b', 'e b']


def test_eda_rq1() -> None:
    """
    Tests the function eda.rq1.
    """
    res = eda.rq1(planets())
    assert list(res['pl_name']) == ['a b', 'b b']
    assert list(res['evolved_rad']) == [True, False]
    assert list(res['evolved_logg']) == [True, False]


def test_eda_rq2() -> None:
    """
    Tests the function eda.rq2.
    """
    res = eda.rq2(planets())
    assert list(res['pl_name']) == ['b c']
    assert res['mass_bin'].iloc[0] == '10-30'


def test_eda_rq2_one_per_host() -> None:
    """
    Tests that the function eda.rq2 keeps one planet per host.
    """
    df = planets()
    df.loc[1, ['pl_bmasse', 'pl_rade']] = [25, 4]
    res = eda.rq2(df, seed=1)
    assert res['hostname'].value_counts().max() == 1
    assert len(res) == 1


def test_eda_rq3() -> None:
    """
    Tests the function eda.rq3.
    """
    res = eda.rq3(planets())
    assert list(res['pl_name']) == ['a b', 'c b', 'e b']
    assert list(res['system']) == ['single', 'single', 'single']
    assert list(res['period_bin']) == ['1-5', '>100', '20-100']


def test_rq1_prepare() -> None:
    """
    Checks that prepare converts Earth radii to Jupiter radii on a copy.
    """
    df = pd.DataFrame({'pl_rade': [11.209, 22.418]})
    res = rq1.prepare(df)
    assert np.allclose(res['radius'], [1.0, 2.0])
    assert 'radius' not in df.columns


def test_rq1_fit_ols() -> None:
    """
    Checks that fit_ols recovers the evolved slope and drops NaNs.
    """
    df = pd.DataFrame({
        'log_pl_bmasse': [1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.5],
        'log_pl_insol': [2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 2.0, 2.0, np.nan],
        'evolved_rad': [False, False, False, False, False, False,
                        True, True, False],
        'radius': [1.1, 0.9, 1.5, 1.3, 1.3, 1.1, 1.6, 1.4, 2.0],
    })
    res = rq1.fit_ols(df, 'evolved_rad', False)
    assert res['n'] == 8
    assert np.isclose(res['coef'], 0.5)
    assert res['ci_low'] < res['coef'] < res['ci_high']
    assert 0 <= res['pvalue'] < 1


def test_rq2_precise_mass() -> None:
    """
    Tests that rq2.precise_mass keeps only planets under 20% mass error.
    """
    df = pd.DataFrame({
        'pl_bmasse': [10.0, 20.0, 25.0],
        'pl_bmasseerr1': [1.5, 4.0, np.nan],
    })
    res = rq2.precise_mass(df)
    assert list(res['pl_bmasse']) == [10.0]


def test_rq2_partial_residuals() -> None:
    """
    Tests that rq2.partial_residuals recovers the metallicity term.
    """
    df = pd.DataFrame({
        'log_pl_bmasse': [1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 1.5],
        'log_pl_insol': [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, np.nan],
        'st_met': [-0.2, 0.2, -0.2, 0.2, -0.2, 0.2, 0.0],
    })
    df['log_pl_rade'] = (0.4 + 0.3 * df['log_pl_bmasse']
                         + 0.1 * df['log_pl_insol'] + 0.5 * df['st_met'])
    met, resid = rq2.partial_residuals(df)
    assert len(met) == 6
    assert np.allclose(resid, 0.5 * met)


def test_rq3_prepare() -> None:
    """
    Tests rq3.prepare filtering and derived columns.
    """
    df = pd.DataFrame({
        'pl_orbper': [10.0, 100.0, 10.0, 10.0],
        'pl_bmasse': [30.0, 50.0, 10.0, np.nan],
        'system': ['single', 'single', 'multi', 'single'],
    })
    res = rq3.prepare(df)
    assert np.allclose(res['log_per'], [1.0, 1.0])
    assert list(res['single']) == [1, 0]
    assert list(res['size']) == ['giant', 'small']
    assert len(df) == 4


def test_rq3_bin_summary() -> None:
    """
    Tests rq3.bin_summary mean, count, and standard error.
    """
    df = pd.DataFrame({
        'period_bin': ['1-5', '1-5', '5-20', '5-20'],
        'system': ['single', 'single', 'multi', 'multi'],
        'pl_orbeccen': [0.1, 0.3, 0.2, 0.2],
    })
    res = rq3.bin_summary(df, ['period_bin', 'system'])
    assert math.isclose(res.loc[('1-5', 'single'), 'mean'], 0.2)
    assert res.loc[('1-5', 'single'), 'count'] == 2
    assert math.isclose(res.loc[('1-5', 'single'), 'se'], 0.1)
    assert math.isclose(res.loc[('5-20', 'multi'), 'mean'], 0.2)
    assert res.loc[('5-20', 'multi'), 'se'] == 0.0


def main():
    test_missing()
    test_add_logs()
    test_measured()
    test_eda_rq1()
    test_eda_rq2()
    test_eda_rq2_one_per_host()
    test_eda_rq3()
    test_rq1_prepare()
    test_rq1_fit_ols()
    test_rq2_precise_mass()
    test_rq2_partial_residuals()
    test_rq3_prepare()
    test_rq3_bin_summary()
    print('All tests passed')


if __name__ == '__main__':
    main()
