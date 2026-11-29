# Saudi Arabia Dust Storm Predictor

A browser app that predicts the chance of a dust-storm day for 9 Saudi cities (Riyadh, Buraidah,
Hail, Sakaka, Tabuk, Dammam, Al-Ahsa, Jeddah, Najran). It's trained on **real NASA POWER daily
data for 2015–2024** and shows NASA's MODIS satellite record of dust storms (2003–2022).

**Open it:** double-click `site/index.html`. No server or install is needed; it works offline in any
modern browser with WebGL.

## What's inside the app
| Tab | What it does |
|---|---|
| **Predict** | 3D relief map of Saudi Arabia with NASA dust-storm frequency per city and a draped NASA dust layer, an animated dust plume, the predicted probability with risk level, sliders for the forecast weather, a Shapley "what's driving it" chart, and a 3D risk landscape (wind × soil wetness). Links to Google Maps satellite and Google Earth 3D for each city. |
| **Explore data** | Daily AOD and model probability, the NASA dust-intensity profile (3D, month × intensity), city × month dust-storm frequency (3D bars), a 3D wind/humidity/AOD scatter, and 3D yearly AOD ribbons for all cities. |
| **Model performance** | Test-year scores for gradient boosting, random forest and logistic regression plus a wind-only baseline, the confusion matrix, 3D feature importance, the ROC curve, and a city-by-city comparison of the training data with NASA's dust climate. |
| **Your NASA data** | Load real NASA POWER daily files (CSV/JSON) to score them, check accuracy and retrain the model in the browser. Load a new NASA MODIS `fds.json`. |

## Data
1. **NASA MODIS dust-storm frequency (real, included):** *Climatological Monthly Frequency of Dust Storm
   over Land for Varying Intensities*, MODIS Aqua Deep Blue C6.1, 0.1° grid, 2003–2022.
   Ginoux, P. (2025), MYDFDS_CLM_GLB_L3 v1, NASA GES DISC, doi:10.5067/0U8YH42HD3QK.
   For each month it gives the % of days when dust optical depth (DOD) passed 0.025, 0.05, 0.1, 0.2, 0.5,
   0.75, 1 or 2. Two quality flags are provided: 1, recommended over dust sources like Arabia, and 3,
   strict. The app keeps each city's monthly values (3×3-cell mean, about 30 km) and a 0.2° grid over
   the region: `site/data/fds.json` and `fds.js`.
   *Notes on the files:* the variables are named `foo_dod1_gt_threshold` / `foo_dod3_gt_threshold`,
   and the 4th intensity level is 0.2. NASA's README text says 0.25.
2. **Daily weather and haze (real, used for training):** NASA POWER daily point data, 2015-01-01 to
   2024-12-31, for the 9 cities (`data/nasa_power_saudi.csv`, 32,877 city-days, no gaps). Weather comes
   from MERRA-2 (wind, direction, temperature, humidity, pressure, rain, soil wetness). Aerosol optical
   depth `AOD_55` comes from CERES SYN1deg. Source: NASA Langley Research Center POWER project.
   Dust-storm days (AOD ≥ 1) per year: Dammam 28.6, Al-Ahsa 28.2, Riyadh 10.5, Najran 8.1, Buraidah 4.8,
   Sakaka 2.3, Hail 2.2, Jeddah 2.2, Tabuk 0.5. 2022 was the dustiest year.
3. **Simulated sample (kept as a fallback):** `data/saudi_dust_sample_SIMULATED.csv`, simulated weather in
   NASA POWER format with dust seasons tuned to NASA MODIS. It isn't used by the current model.

## Model
- Label: dust-storm day = daily AOD at 550 nm ≥ 1.
- Inputs: max/mean 10 m wind, yesterday's max wind, a north-westerly (Shamal) wind component, max
  temperature, humidity, pressure change, 3-day rain, soil wetness, **yesterday's AOD** (dust already in
  the air, known before the forecast day), season and location.
- Gradient-boosted trees (250 trees, depth 3), compared with logistic regression, a random forest and a
  wind-only rule. Trained on 2015–2023; the alert threshold maximises F1 on out-of-fold predictions
  (3 folds of whole years). Tested on 2024, which the model never saw.
- 2024 test year (9 cities, 50 dust-storm days): **ROC AUC 0.964**, recall 60%, precision 30%,
  F1 0.40, against F1 0.10 for a wind-only rule. Yesterday's AOD raised F1 from 0.21 to 0.40.
- **Calibration to NASA MODIS** (off by default): re-bases the probability to MODIS's observed frequency
  for the city, month and chosen intensity (prior shift:
  logit p' = logit p + logit b_MODIS − logit b_training).

## Folders
- `site/`: the app (`index.html`, `core.js` model and parsing, `gl3d.js` WebGL engine, `views3d.js` 3D
  map and charts, `data/`). `site/google-maps-3d.html` is the Google Maps edition (needs your API key).
- `scripts/fetch_nasa_power.py`: downloads real daily NASA POWER weather for the 9 cities.
- `scripts/combine_power_csv.py`: combines POWER CSV files downloaded in the browser (one per city)
  into `data/nasa_power_saudi.csv`.
- `scripts/fetch_modis_fds.py`: rebuilds `fds.json` / `fds.js` from the MODIS `.nc` files. It reads
  with netCDF4, xarray or the HDF5 C library, whichever is available.
- `scripts/simulate_sample_data.py`: the simulated weather sample; `--tune-to fds.json` matches NASA's
  dust seasons.
- `scripts/train_model.py`: trains, evaluates and exports the models (also refreshes `data/*.js`).
- `scripts/make_terrain.py`: the approximate 3D relief (modelled landforms, not survey elevation).
- `tests/`: checks that the JavaScript model matches scikit-learn, plus tests of the MODIS extraction.

## Rebuild everything
```bash
cd scripts
pip install numpy pandas scikit-learn matplotlib earthaccess netCDF4
# 1. NASA MODIS dust climate (files from Earthdata Search, or --download with an Earthdata login)
python fetch_modis_fds.py --files "../data/modis_fds/*.nc"
# 2. Real daily NASA POWER data: download with the script ...
python fetch_nasa_power.py --start 2015-01-01 --end 2024-12-31 --out ../data/nasa_power_saudi.csv
#    ... or combine CSVs you downloaded in the browser (one per city)
python combine_power_csv.py "../data/nasa_power/*.csv" --out ../data/nasa_power_saudi.csv
# 3. Train (about 1 minute) and refresh the app's data files
python train_model.py ../data/nasa_power_saudi.csv ../site/data
```
Then open `site/index.html`.

### Downloading the MODIS files
1. Free account at https://urs.earthdata.nasa.gov. Under Applications → Authorized Apps, approve
   **NASA GESDISC DATA ARCHIVE**.
2. Download the 8 files from https://search.earthdata.nasa.gov/search/granules?p=C3372183299-GES_DISC
   (or run `python fetch_modis_fds.py --download`, which asks for your login).
3. Put them in `data/modis_fds/` and run step 1 above.

### Troubleshooting (Windows / Anaconda)
`_ARRAY_API not found` or "`np.round_` was removed in the NumPy 2.0 release" means an older Anaconda
package clashes with NumPy 2. Use a clean environment:
```
conda create -n dust python=3.11 -y
conda activate dust
pip install earthaccess netCDF4 numpy
python fetch_modis_fds.py --files "..\data\modis_fds\*.nc"
```

## Google Maps 3D edition
`site/google-maps-3d.html` draws NASA dust-storm frequency, or model risk for a forecast you set, as 3D
columns on real Google Maps (deck.gl). You need a Maps JavaScript API key with billing on, and a
**vector Map ID** for 3D tilt. Open the page, paste the key and Map ID, then hold Shift and drag to
tilt. The key stays in your browser.

Not an official forecast. For dust warnings, follow Saudi Arabia's National Center for Meteorology.
