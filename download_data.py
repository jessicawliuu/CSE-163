"""
Jessica Liu
CSE 163 AC

Downloads the EPA AirData daily PM2.5 FRM/FEM Mass (parameter 88101)
summary files for 2000 to 2025 into the data folder, so the analysis can
be reproduced from the original public files. Files that are already
downloaded are skipped.
"""

import os
import urllib.request

URL = 'https://aqs.epa.gov/aqsweb/airdata/daily_88101_{}.zip'
DATA_FOLDER = 'data'
FIRST_YEAR = 2000
LAST_YEAR = 2025


def file_names(first_year: int, last_year: int) -> list[str]:
    """
    Returns the EPA file names for every year from first_year to
    last_year, inclusive.
    """
    return [f'daily_88101_{year}.zip'
            for year in range(first_year, last_year + 1)]


def download(folder: str, first_year: int, last_year: int) -> None:
    """
    Downloads the yearly EPA files from first_year to last_year into the
    given folder, creating it if needed and skipping files that exist.
    """
    os.makedirs(folder, exist_ok=True)
    for year in range(first_year, last_year + 1):
        path = os.path.join(folder, f'daily_88101_{year}.zip')
        if os.path.exists(path):
            print('Already have', path)
        else:
            print('Downloading', path)
            urllib.request.urlretrieve(URL.format(year), path)


def main():
    download(DATA_FOLDER, FIRST_YEAR, LAST_YEAR)


if __name__ == '__main__':
    main()
