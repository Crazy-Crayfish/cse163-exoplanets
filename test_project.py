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


def metal_planets() -> pd.DataFrame:
    """
    Returns a small DataFrame with every column the rq2 helpers use, where
    log radius depends on log mass and metallicity, and one planet has no
    metallicity.
    """
    df = pd.DataFrame({
        'log_pl_bmasse': [1.0, 1.0, 1.5, 1.5, 2.0, 2.0, 1.2, 1.2, 1.8, 1.8,
                          1.4],
        'log_pl_insol': [1.0, 1.0, 2.0, 2.0, 1.2, 1.2, 1.8, 1.8, 0.8, 0.8,
                         1.0],
        'st_teff': [5000.0, 5000.0, 5500.0, 5500.0, 6000.0, 6000.0,
                    5200.0, 5200.0, 5100.0, 5100.0, 5500.0],
        'st_met': [-0.2, 0.2] * 5 + [np.nan],
        'log_st_age': [0.2, 0.2, 0.5, 0.5, 0.3, 0.3, 0.9, 0.9, 0.6, 0.6, 0.5],
        'discoverymethod': ['Transit'] * 11,
        'pl_bmasse': [10.0, 10.0, 20.0, 20.0, 30.0, 30.0, 15.0, 15.0,
                      25.0, 25.0, 15.0],
        'pl_bmasseerr1': [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 1.5, 1.5,
                          2.5, 2.5, 1.5],
        'pl_rade': [2.0, 2.0, 4.0, 4.0, 6.0, 6.0, 3.0, 3.0, 5.0, 5.0, 3.0],
        'pl_radeerr1': [0.2, 0.2, 0.4, 0.4, 0.6, 0.6, 0.3, 0.3, 0.5, 0.5, 0.3],
    })
    return df.assign(log_pl_rade=0.4 + 0.3 * df['log_pl_bmasse']
                     + 0.5 * df['st_met'])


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
    Tests the function rq1.prepare.
    """
    df = pd.DataFrame({'pl_rade': [11.209, 22.418]})
    res = rq1.prepare(df)
    assert np.allclose(res['radius'], [1.0, 2.0])
    assert 'radius' not in df.columns


def test_rq1_get_terms() -> None:
    """
    Tests the function rq1.get_terms.
    """
    assert rq1.get_terms() == ['log_pl_bmasse', 'log_pl_insol']
    assert rq1.get_terms('evolved_rad') == [
        'log_pl_bmasse', 'log_pl_insol', 'evolved_rad']
    assert rq1.get_terms('evolved_logg', True) == [
        'log_pl_bmasse', 'log_pl_insol', 'evolved_logg',
        'st_teff', 'st_mass', 'st_met']


def test_rq1_compute_residuals() -> None:
    """
    Tests the function rq1.compute_residuals.
    """
    df = pd.DataFrame({
        'radius': [1.6, 1.9, 1.5, 1.8, 2.0],
        'log_pl_bmasse': [2.0, 2.0, 2.0, 3.0, 2.5],
        'log_pl_insol': [2.0, 3.0, 3.0, 2.0, np.nan],
        'evolved_rad': [False, True, False, True, False],
    })
    res = rq1.compute_residuals(df)
    assert len(res) == 4
    assert np.allclose(res['residual'], [0.0, 0.2, -0.2, 0.0], atol=1e-12)


def test_rq2_build_formula() -> None:
    """
    Tests the function rq2.build_formula.
    """
    df = metal_planets()
    assert rq2.build_formula(df) == (
        'log_pl_rade ~ log_pl_bmasse + log_pl_insol + st_teff + st_met + '
        'log_st_age')
    assert rq2.build_formula(df, include_met=False) == (
        'log_pl_rade ~ log_pl_bmasse + log_pl_insol + st_teff + log_st_age')
    df.loc[0, 'discoverymethod'] = 'Radial Velocity'
    assert rq2.build_formula(df).endswith('+ C(discoverymethod)')


def test_rq2_partial_residuals() -> None:
    """
    Tests the function rq2.partial_residuals.
    """
    met, resid = rq2.partial_residuals(metal_planets())
    assert len(met) == 10
    assert np.allclose(resid, 0.5 * met)


def test_rq2_odr_errors() -> None:
    """
    Tests the function rq2.odr_errors.
    """
    df = metal_planets().dropna()
    preds_err, radius_err = rq2.odr_errors(df)
    assert preds_err.shape == (len(rq2.PREDICTORS), len(df))
    assert np.allclose(preds_err[0], 0.1 / math.log(10))
    assert np.allclose(radius_err, 0.1 / math.log(10))
    met = rq2.PREDICTORS.index('st_met')
    assert np.allclose(preds_err[met], rq2.TINY_SCALE * df['st_met'].std())


def test_rq3_prepare() -> None:
    """
    Tests the function rq3.prepare.
    """
    df = pd.DataFrame({'pl_orbper': [10, 100, 1000],
                       'system': ['single', 'multi', 'single'],
                       'log_pl_bmasse': [1.0, np.nan, 2.0]})
    res = rq3.prepare(df)
    assert list(res['log_per']) == [1, 3]
    assert list(res['single']) == [1, 1]
    assert len(df) == 3


def test_rq3_transition() -> None:
    """
    Tests the function rq3.transition.
    """
    params = pd.Series({'single': -0.2, 'log_per:single': 0.1})
    assert math.isclose(rq3.transition(params, 0, 4), 100)
    assert np.isnan(rq3.transition(params, 0, 1))
    flat = pd.Series({'single': -0.2, 'log_per:single': 0})
    assert np.isnan(rq3.transition(flat, 0, 4))
    shrinking = pd.Series({'single': 0.2, 'log_per:single': -0.1})
    assert np.isnan(rq3.transition(shrinking, 0, 4))


def test_rq3_widens() -> None:
    """
    Tests the function rq3.widens.
    """
    growing = pd.Series({'single': -0.2, 'log_per:single': 0.1})
    shrinking = pd.Series({'single': 0.2, 'log_per:single': -0.1})
    assert rq3.widens(growing, 4)
    assert not rq3.widens(growing, 1)
    assert not rq3.widens(shrinking, 0)


def main():
    test_missing()
    test_add_logs()
    test_measured()
    test_eda_rq1()
    test_eda_rq2()
    test_eda_rq2_one_per_host()
    test_eda_rq3()
    test_rq1_prepare()
    test_rq1_get_terms()
    test_rq1_compute_residuals()
    test_rq2_build_formula()
    test_rq2_partial_residuals()
    test_rq2_odr_errors()
    test_rq3_prepare()
    test_rq3_transition()
    test_rq3_widens()
    print('All tests passed')


if __name__ == '__main__':
    main()
