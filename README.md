# Stellar Properties, Multiplicity, and Exoplanet Sizes and Orbits

CSE 163 final project by David Hodack. It uses the NASA Exoplanet Archive to test how host stars shape exoplanet sizes and orbits. The three research questions and all results are explained in the report.

## Setup

1. Install Python 3.10 or newer.
2. From this folder, install the libraries listed in `requirements.txt`. These are pandas, numpy, matplotlib, seaborn, and statsmodels:

   ```
   pip install -r requirements.txt
   ```

   A virtual environment is optional, but recommended:

   ```
   python -m venv .venv
   .venv\Scripts\activate        (Windows)
   source .venv/bin/activate     (Mac/Linux)
   pip install -r requirements.txt
   ```

3. Data: the code reads `pscomppars.csv` (about 80 MB) from this folder. The file is not in the repository. The first run downloads it automatically from the NASA Exoplanet Archive. If you prefer, download it yourself from https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+*+from+pscomppars&format=csv and save it as `pscomppars.csv` in this folder.

   The archive is updated every week, so a newer download can change the numbers slightly. The report uses the copy downloaded on November 18, 2026.

## Running

Run every command from this folder:

```
python main.py
```

This runs the whole analysis and takes under a minute. It prints the results for each research question and saves the report's figures to `figures/`.

```
python eda.py
```

This prints the exploratory data analysis (missing data, summaries, sample sizes) and saves the EDA figures.

```
python test_project.py
```

This runs the tests and prints `All tests passed`.

Each research question can also be run on its own with `python rq1.py`, `python rq2.py`, or `python rq3.py`.

## Files

- `eda.py`: downloads and loads the data, adds log columns, and builds the cleaned sample for each research question (`rq1`, `rq2`, `rq3`). It also runs the exploratory analysis.
- `rq1.py`: RQ1, re-inflation. Regressions of giant-planet radius on mass, insolation, and an evolved-host flag, with and without host controls.
- `rq2.py`: RQ2, metallicity and Neptune-mass radii. A regression in each mass bin, plus a check using only planets with precise masses.
- `rq3.py`: RQ3, eccentricity of single vs multi-planet systems. Mean eccentricity by period bin and a regression for where the two groups cross, pooled and split into giant and small planets.
- `main.py`: runs RQ1-RQ3 in order. This is the file to run to reproduce the report.
- `test_project.py`: tests for the cleaning functions and analysis helpers, run on small hand-made DataFrames.
- `requirements.txt`: the libraries needed.
- `figures/`: output figures.
