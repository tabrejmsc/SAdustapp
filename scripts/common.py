"""Shared settings for the Saudi Arabia dust storm predictor.

Locations, the NASA POWER parameters we use, the dust-storm label rule and
feature engineering live here so the collector, the trainer and the web app
all agree on them.
"""
import numpy as np

# name, latitude, longitude, region
LOCATIONS = [
    ("Riyadh",   24.71, 46.68, "Central"),
    ("Buraidah", 26.33, 43.97, "Qassim"),
    ("Hail",     27.52, 41.69, "North"),
    ("Sakaka",   29.97, 40.21, "Al-Jouf"),
    ("Tabuk",    28.38, 36.57, "Northwest"),
    ("Dammam",   26.43, 50.10, "Eastern (coast)"),
    ("Al-Ahsa",  25.38, 49.59, "Eastern (inland)"),
    ("Jeddah",   21.49, 39.19, "Western (coast)"),
    ("Najran",   17.49, 44.13, "South"),
]

# NASA POWER daily point parameters (MERRA-2 meteorology + aerosol).
POWER_PARAMETERS = [
    "T2M",          # Temperature at 2 m (C)
    "T2M_MAX",      # Max temperature at 2 m (C)
    "T2M_MIN",      # Min temperature at 2 m (C)
    "RH2M",         # Relative humidity at 2 m (%)
    "QV2M",         # Specific humidity at 2 m (g/kg)
    "WS10M",        # Wind speed at 10 m (m/s)
    "WS10M_MAX",    # Max wind speed at 10 m (m/s)
    "WD10M",        # Wind direction at 10 m (degrees, from)
    "PS",           # Surface pressure (kPa)
    "PRECTOTCORR",  # Precipitation, bias corrected (mm/day)
    "GWETTOP",      # Surface soil wetness (0-1)
    "ALLSKY_SFC_SW_DWN",  # All-sky surface shortwave (kWh/m2/day)
    "AOD_55",       # Aerosol optical depth at 550 nm (unitless) -> label source
]

# A day counts as a dust storm day when the MERRA-2 aerosol optical depth
# at 550 nm reaches this value (heavy dust loading over the Arabian Peninsula).
DUST_AOD_THRESHOLD = 1.0

# Model inputs. Today's AOD and radiation are NOT inputs (they are the dust itself); yesterday's AOD is,
# because it is observed before the forecast day and dust lingers.
FEATURES = [
    "WS10M_MAX",       # max wind (m/s)
    "WS10M",           # mean wind (m/s)
    "WS10M_MAX_LAG1",  # yesterday's max wind (m/s) - lingering / transported dust
    "WD_NW",           # cos(direction - 315 deg): +1 = from NW (Shamal), -1 = from SE
    "T2M_MAX",         # max temperature (C)
    "RH2M",            # relative humidity (%)
    "PS_CHG",          # pressure change vs previous day (kPa) - frontal passage
    "PRECIP_3D",       # rain in the last 3 days incl. today (mm)
    "GWETTOP",         # surface soil wetness (0-1)
    "AOD_LAG1",        # yesterday's aerosol optical depth - dust already in the air (persistence)
    "DOY_SIN",         # season
    "DOY_COS",
    "LAT",
    "LON",
]

FEATURE_LABELS = {
    "WS10M_MAX": "Max wind speed (m/s)",
    "WS10M": "Mean wind speed (m/s)",
    "WS10M_MAX_LAG1": "Yesterday's max wind (m/s)",
    "WD_NW": "North-westerly wind component",
    "T2M_MAX": "Max temperature (°C)",
    "RH2M": "Relative humidity (%)",
    "PS_CHG": "Pressure change vs yesterday (kPa)",
    "PRECIP_3D": "Rain, last 3 days (mm)",
    "GWETTOP": "Surface soil wetness (0–1)",
    "AOD_LAG1": "Yesterday's haze (AOD)",
    "DOY_SIN": "Season (sin)",
    "DOY_COS": "Season (cos)",
    "LAT": "Latitude",
    "LON": "Longitude",
}


def add_features(df):
    """Add model features. Expects one row per location per day with DATE, LOCATION,
    LAT, LON and the POWER parameters. Works on real or sample data."""
    import pandas as pd  # imported here so scripts that only need LOCATIONS don't load pandas

    df = df.copy()
    df["DATE"] = pd.to_datetime(df["DATE"])
    df = df.sort_values(["LOCATION", "DATE"]).reset_index(drop=True)
    precip = "PRECTOTCORR" if "PRECTOTCORR" in df else "PRECTOT"
    g = df.groupby("LOCATION", sort=False)
    df["WS10M_MAX_LAG1"] = g["WS10M_MAX"].shift(1)
    df["PS_CHG"] = g["PS"].diff()
    df["PRECIP_3D"] = g[precip].transform(lambda s: s.rolling(3, min_periods=1).sum())
    if "AOD_55" in df:
        df["AOD_LAG1"] = g["AOD_55"].shift(1)
    df["WD_NW"] = np.cos(np.deg2rad(df["WD10M"] - 315.0))
    doy = df["DATE"].dt.dayofyear
    df["DOY_SIN"] = np.sin(2 * np.pi * doy / 365.25)
    df["DOY_COS"] = np.cos(2 * np.pi * doy / 365.25)
    if "AOD_55" in df:
        # days without an AOD value stay unlabelled (NaN) instead of counting as "no dust storm"
        df["DUST_STORM"] = np.where(df["AOD_55"].notna(), (df["AOD_55"] >= DUST_AOD_THRESHOLD).astype(float), np.nan)
    return df
