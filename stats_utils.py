"""
David Hodack
CSE 163 Final Project

Resampling helpers shared by the research question modules: a bootstrap
that resamples host stars, a percentile interval, and a permutation test.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd


def bootstrap(df: pd.DataFrame, stat: Callable, n_resamples: int = 1000,
              seed: int = 0) -> np.ndarray:
    """
    Takes a DataFrame with a hostname column, a function stat that takes a
    DataFrame and returns a number, the number of resamples, and a random
    seed. Resamples the host stars with replacement (keeping all planets of
    each chosen host) and returns an array with stat of each resample.
    """
    rng = np.random.default_rng(seed)
    hosts = [group for _, group in df.groupby('hostname')]
    results = []
    for _ in range(n_resamples):
        picks = rng.integers(0, len(hosts), len(hosts))
        sample = pd.concat([hosts[pick] for pick in picks], ignore_index=True)
        results.append(stat(sample))
    return np.array(results)


def ci(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """
    Takes an array of values and a confidence level, and returns the lower
    and upper ends of the percentile interval, ignoring NaN values.
    """
    tail = (1 - level) / 2 * 100
    return (np.nanpercentile(values, tail),
            np.nanpercentile(values, 100 - tail))


def permutation(df: pd.DataFrame, col: str, stat: Callable,
                n_resamples: int = 1000, seed: int = 0) -> float:
    """
    Takes a DataFrame, the name of a column to shuffle, a function stat that
    takes a DataFrame and returns a number, the number of shuffles, and a
    random seed. Returns the two-sided permutation p-value of stat.
    """
    rng = np.random.default_rng(seed)
    observed = stat(df)
    count = 0
    for _ in range(n_resamples):
        shuffled = df.assign(**{col: rng.permutation(df[col].values)})
        if abs(stat(shuffled)) >= abs(observed):
            count += 1
    return (count + 1) / (n_resamples + 1)
