"""Combine NASA POWER daily point CSV files (downloaded from the API or the Data Access Viewer)
into the single tidy CSV that train_model.py reads.

Each file's header holds its latitude/longitude; the file is matched to the nearest city in
common.LOCATIONS (within 0.25 deg). Fill values (-999) become empty cells.

    python combine_power_csv.py "../data/nasa_power/*.csv" --out ../data/nasa_power_saudi.csv
"""
import argparse
import glob
import io
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LOCATIONS  # noqa: E402

LOC_RE = re.compile(r"latitude\s+(-?[\d.]+)\s+longitude\s+(-?[\d.]+)", re.I)


def read_power_csv(path):
    text = open(path, encoding="utf-8", errors="replace").read()
    end = text.find("-END HEADER-")
    if end < 0:
        raise ValueError(f"{path}: not a NASA POWER CSV (no -END HEADER- line)")
    m = LOC_RE.search(text[:end])
    if not m:
        raise ValueError(f"{path}: no latitude/longitude in the header")
    lat, lon = float(m.group(1)), float(m.group(2))
    df = pd.read_csv(io.StringIO(text[end + len("-END HEADER-"):].strip()))
    df.columns = [c.strip().upper() for c in df.columns]
    if {"YEAR", "MO", "DY"} <= set(df.columns):
        date = pd.to_datetime(dict(year=df.YEAR, month=df.MO, day=df.DY))
    elif {"YEAR", "DOY"} <= set(df.columns):
        date = pd.to_datetime(df.YEAR.astype(str), format="%Y") + pd.to_timedelta(df.DOY - 1, unit="D")
    else:
        raise ValueError(f"{path}: no YEAR/MO/DY or YEAR/DOY columns")
    params = [c for c in df.columns if c not in ("YEAR", "MO", "DY", "DOY", "LAT", "LON")]
    vals = df[params].apply(pd.to_numeric, errors="coerce")
    vals = vals.mask(vals <= -998)
    return lat, lon, date, vals


def nearest_city(lat, lon, tol=0.25):
    best = min(LOCATIONS, key=lambda c: (c[1] - lat) ** 2 + (c[2] - lon) ** 2)
    if abs(best[1] - lat) > tol or abs(best[2] - lon) > tol:
        return None
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="POWER CSV files or glob patterns")
    ap.add_argument("--out", default="../data/nasa_power_saudi.csv")
    a = ap.parse_args()
    paths = sorted({p for pat in a.files for p in glob.glob(pat)})
    frames = []
    for p in paths:
        lat, lon, date, vals = read_power_csv(p)
        city = nearest_city(lat, lon)
        if city is None:
            print(f"skip {os.path.basename(p)}: ({lat}, {lon}) is not one of the app's cities")
            continue
        name, clat, clon, region = city
        out = pd.concat([pd.DataFrame({"DATE": date.dt.strftime("%Y-%m-%d"), "LOCATION": name, "REGION": region,
                                       "LAT": clat, "LON": clon}), vals.reset_index(drop=True)], axis=1)
        miss = int(vals.isna().any(axis=1).sum())
        print(f"{name:9s} {os.path.basename(p)[-60:]}  {len(out)} days  {out.DATE.iloc[0]} -> {out.DATE.iloc[-1]}  rows with gaps: {miss}")
        frames.append(out)
    if not frames:
        raise SystemExit("No usable files.")
    df = pd.concat(frames, ignore_index=True).sort_values(["LOCATION", "DATE"])
    dup = df.duplicated(["LOCATION", "DATE"]).sum()
    if dup:
        print(f"dropping {dup} duplicate city-days")
        df = df.drop_duplicates(["LOCATION", "DATE"], keep="last")
    df.to_csv(a.out, index=False)
    print(f"Saved {len(df):,} rows, {df.LOCATION.nunique()} cities -> {a.out}")


if __name__ == "__main__":
    main()
