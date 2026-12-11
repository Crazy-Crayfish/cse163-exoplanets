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
    print('=== RQ1: radius of giants around evolved stars ===')
    rq1.run(df)
    print('\n=== RQ2: host metallicity and planet radius by mass bin ===')
    rq2.run(df)
    print('\n=== RQ3: single vs multi eccentricity by period and size ===')
    rq3.run(df)


if __name__ == '__main__':
    main()
