"""Download real daily NASA POWER (MERRA-2) data for Saudi Arabian locations.

Usage:
    pip install requests pandas
    python fetch_nasa_power.py --start 2021-01-01 --end 2024-12-31 --out ../data/nasa_power_saudi.csv

Output: one tidy CSV, one row per location per day, columns
DATE, LOCATION, REGION, LAT, LON, <POWER parameters...>
which train_model.py and the web app both read.

API docs: https://power.larc.nasa.gov/docs/services/api/temporal/daily/
"""
import argparse
import sys
import time

import pandas as pd
import requests

from common import LOCATIONS, POWER_PARAMETERS

API = "https://power.larc.nasa.gov/api/temporal/daily/point"


def fetch_point(lat, lon, start, end, params, community="RE", retries=3):
    query = {
        "parameters": ",".join(params),
        "community": community,
        "latitude": lat,
        "longitude": lon,
        "start": start,
        "end": end,
        "format": "JSON",
        "time-standard": "UTC",
    }
    for attempt in range(1, retries + 1):
        r = requests.get(API, params=query, timeout=120)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 422:
            # Usually an unknown parameter; surface the API's message.
            raise ValueError(r.text[:500])
        print(f"  HTTP {r.status_code}, retry {attempt}/{retries}", file=sys.stderr)
        time.sleep(5 * attempt)
    r.raise_for_status()


def to_frame(payload, name, region, lat, lon):
    par = payload["properties"]["parameter"]
    df = pd.DataFrame(par)  # index = YYYYMMDD, columns = parameters
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.mask(df <= -998)  # NASA POWER fill value -999 -> NaN (keeps float columns)
    df.insert(0, "LON", lon)
    df.insert(0, "LAT", lat)
    df.insert(0, "REGION", region)
    df.insert(0, "LOCATION", name)
    df.index.name = "DATE"
    return df.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--out", default="../data/nasa_power_saudi.csv")
    args = ap.parse_args()
    start = args.start.replace("-", "")
    end = args.end.replace("-", "")

    params = list(POWER_PARAMETERS)
    frames = []
    for name, lat, lon, region in LOCATIONS:
        print(f"Fetching {name} ({lat}, {lon}) {start}-{end} ...")
        try:
            payload = fetch_point(lat, lon, start, end, params)
        except ValueError as e:
            # If the aerosol parameter is not offered, continue without it.
            if "AOD_55" in params:
                print(f"  API rejected the request ({e}); retrying without AOD_55", file=sys.stderr)
                params = [p for p in params if p != "AOD_55"]
                payload = fetch_point(lat, lon, start, end, params)
            else:
                raise
        frames.append(to_frame(payload, name, region, lat, lon))
        time.sleep(1.5)  # be polite to the API

    out = pd.concat(frames, ignore_index=True)
    out.to_csv(args.out, index=False)
    print(f"Saved {len(out):,} rows to {args.out}")
    if "AOD_55" not in out:
        print("NOTE: no AOD_55 column - the dust-storm label cannot be computed. "
              "Add an AOD source (e.g. MERRA-2 M2T1NXAER TOTEXTTAU) before training.")


if __name__ == "__main__":
    main()
