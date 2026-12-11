"""
David Hodack
CSE 163 Final Project

Runs the analysis for all three research questions on the NASA Exoplanet
Archive table, printing the results and saving the figures.
"""

import eda
import rq1
import rq2
import rq3


def main():
    df = eda.add_logs(eda.load()[eda.COLS])
    print('=== RQ1: re-inflation around evolved stars ===')
    rq1.run(df)
    print('\n=== RQ2: metallicity and Neptune-mass radii ===')
    rq2.run(df)
    print('\n=== RQ3: eccentricity of single vs multi-planet systems ===')
    rq3.run(df)


if __name__ == '__main__':
    main()
