# Up in Smoke: Wildfire Smoke and Air Quality in Seattle, 2000-2025

Jessica Liu, CSE 163 AC (Autumn 2026)

This project uses 26 years of EPA daily PM2.5 monitoring data for King County, Washington to ask whether wildfire smoke has changed Seattle's air: how often unhealthy days happen, what typical summer air looks like, how severe the worst smoke events get, and whether smoke overlaps the start of UW's autumn quarter. The full write-up is in the project report (PDF on Gradescope).

## 1. Setup

You need Python 3.10 or newer and these libraries:

```
pip install pandas numpy scipy matplotlib seaborn plotly
```

To run the style checks you also need `flake8` (`pip install flake8`). The code was developed and run on the CSE 163 JupyterHub (pandas 3.0, SciPy 1.17, seaborn 0.13, matplotlib 3.10, Plotly 7.1).

## 2. Get the data

The data is the EPA Air Quality System daily summary data for **PM2.5 FRM/FEM Mass (parameter 88101)**:

- Download page: https://aqs.epa.gov/aqsweb/airdata/download_files.html (section "Daily Summary Data")
- One zipped CSV per year, for example https://aqs.epa.gov/aqsweb/airdata/daily_88101_2024.zip
- Column definitions: https://aqs.epa.gov/aqsweb/airdata/FileFormats.html

The easiest way to get all 26 files (2000-2025, about 115 MB) is to run the download script from the repository folder:

```
python download_data.py
```

This creates a `data/` folder next to the code and saves `daily_88101_2000.zip` through `daily_88101_2025.zip` in it. You can also download them by hand from the page above into a folder named `data/`. **Do not unzip them**; the code reads the zip files directly.

If the `data/` folder is missing, `analysis.py` falls back to `king_county_pm25.csv`, the cleaned King County readings that `air_quality.py` writes. That file gives exactly the same results.

## 3. Run the project

Run these commands from the repository folder:

| Step | Command | What it does | Time |
|---|---|---|---|
| 1 | `python download_data.py` | Downloads the 26 EPA files into `data/` | a few minutes |
| 2 | `python air_quality.py` | EDA: loads and cleans the data, prints the size, missing values and summaries, saves `king_county_pm25.csv` and the three EDA plots | about 1 minute |
| 3 | `python analysis.py` | Final analysis: answers all four research questions, runs the statistical tests, prints everything and saves it to `results.txt`, and saves the report figures and the interactive map in `figures/` | about 1 minute |
| 4 | `python test_air_quality.py` | Tests the data loading and cleaning functions | seconds |
| 5 | `python test_analysis.py` | Tests the analysis functions | seconds |

Steps 4 and 5 print `All tests passed!` and `All analysis tests passed!`. The bootstrap uses a fixed random seed (163), so `results.txt` is the same every time.

To view the interactive Plotly map, open `figures/smoke_map_2020.html` in a web browser (with an internet connection, since the base map tiles are loaded online) and use the slider to step through September 8-21, 2020. JupyterHub's file viewer blocks the base map, so download the file and open it locally. `figures/smoke_map_2020_sep12.png` is a saved still of the map on September 12, 2020, which is the version shown in the report.

## 4. Files

| File | Description |
|---|---|
| `air_quality.py` | Data module (from the EDA). Loads the yearly EPA files, keeps King County, Washington, cleans them (drops the duplicate "1 HOUR" rows and "Excluded" events, one row per monitor per day), builds daily county values (mean and max PM2.5 across monitors), and has the EDA summaries and plots. Running it prints the EDA results. |
| `analysis.py` | Analysis module. Uses `air_quality.py` to answer the research questions: fire-season unhealthy days per year and as a share of monitored days, trend tests (Spearman, Theil-Sen), period comparisons with effect sizes and 95% confidence intervals (Welch t-test, Mann-Whitney U, Hedges' g, Cliff's delta), a bootstrap that resamples whole years, sensitivity checks without the low-coverage years 2006-2010, late-September smoke days, a comparison of monitoring sites during the September 2020 smoke event (Friedman test), and all report figures. |
| `download_data.py` | Downloads the 26 EPA files into `data/`. |
| `test_air_quality.py` | Tests for `air_quality.py`, using `test_data.csv`. |
| `test_analysis.py` | Tests for `analysis.py`, using `test_data.csv` and small hand-made tables where every expected answer was worked out by hand. |
| `test_data.csv` | A 10-row file in the same format as the EPA files, built to cover every cleaning case (other counties and states, a "1 HOUR" duplicate, an "Excluded" event, two monitors on one day, both periods, inside and outside summer). |
| `king_county_pm25.csv` | Cleaned King County readings written by `air_quality.py` (made when you run step 2). |
| `results.txt` | Every number in the report's Results section, written by `analysis.py`. |
| `figures/` | Made by running `analysis.py`: the report figures and `smoke_map_2020.html`, the interactive Plotly map. |

## 5. Notes

- A day is "unhealthy" when at least one King County monitor's 24-hour PM2.5 is at or above 35.5 ug/m3, which is where the EPA AQI goes above 100 ("Unhealthy for Sensitive Groups"). The concentration is used instead of the AQI column so the definition is the same in all 26 years.
- The two periods are 2000-2014 and 2015-2025. "Summer" is July to September and the "fire season" is July to October.
- All code passes `flake8`.
