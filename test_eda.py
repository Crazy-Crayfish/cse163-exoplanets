"""
David Hodack
CSE 163 Final Project, Part 2

Tests the EDA cleaning functions in eda.py on small DataFrames where the
correct answer is known by hand.
"""

import math

import numpy as np
import pandas as pd

import eda


def planets():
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


def test_missing():
    """
    Tests that missing gives the percent of missing rows.
    """
    res = eda.missing(planets())
    assert math.isclose(res['pl_orbeccenerr1'], 100 / 6)
    assert res['pl_rade'] == 0
    assert res.index[0] == 'pl_orbeccenerr1'


def test_add_logs():
    """
    Tests that add_logs adds base-10 logs without changing df.
    """
    df = planets()
    res = eda.add_logs(df)
    assert res.loc[0, 'log_pl_insol'] == np.log10(500)
    assert 'log_pl_insol' not in df.columns


def test_measured():
    """
    Tests that masses estimated from radius are dropped.
    """
    res = eda.measured(planets())
    assert list(res['pl_name']) == ['a b', 'b b', 'b c', 'd b', 'e b']


def test_rq1():
    """
    Tests the RQ1 filters and the two evolved flags. 'd b' fails the
    insolation and radius-error cuts, and the small planets fail the mass
    cut.
    """
    res = eda.rq1(planets())
    assert list(res['pl_name']) == ['a b', 'b b']
    assert list(res['evolved_rad']) == [True, False]
    assert list(res['evolved_logg']) == [True, False]


def test_rq2():
    """
    Tests that the RQ2 sample keeps transiting, measured-mass planets of
    10-150 Earth masses and bins them by mass.
    """
    res = eda.rq2(planets())
    assert list(res['pl_name']) == ['b c']
    assert res['mass_bin'].iloc[0] == '10-30'


def test_rq2_one_per_host():
    """
    Tests that rq2 keeps exactly one planet per host.
    """
    df = planets()
    df.loc[1, ['pl_bmasse', 'pl_rade']] = [25, 4]
    res = eda.rq2(df, seed=1)
    assert res['hostname'].value_counts().max() == 1
    assert len(res) == 1


def test_rq3():
    """
    Tests the RQ3 filters, system type, and period bins. 'b b' has zero
    eccentricity, 'b c' has no eccentricity uncertainty, and 'd b' has a
    period under 1 day.
    """
    res = eda.rq3(planets())
    assert list(res['pl_name']) == ['a b', 'c b', 'e b']
    assert list(res['system']) == ['single', 'single', 'single']
    assert list(res['period_bin']) == ['1-5', '>100', '20-100']


def main():
    test_missing()
    test_add_logs()
    test_measured()
    test_rq1()
    test_rq2()
    test_rq2_one_per_host()
    test_rq3()
    print('All tests passed')


if __name__ == '__main__':
    main()
