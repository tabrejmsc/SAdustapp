"""Pull NASA's MODIS dust-storm frequency climatology into the app.

Dataset: MYDFDS_CLM_GLB_L3 v1 - Climatological Monthly Frequency of Dust Storm over Land
for Varying Intensities, MODIS Aqua Deep Blue C6.1, global 0.1 deg grid, 2003-2022.
DOI 10.5067/0U8YH42HD3QK  (Ginoux, 2025, NASA GES DISC)
https://catalog.data.gov/dataset/climatological-monthly-frequency-of-dust-storm-over-land-for-varying-intensities-based-on-

Each NetCDF-4 file holds one dust-optical-depth (DOD) threshold (0.025 ... 2) with two variables,
dod_modis_flag1_gt_threshold and dod_modis_flag3_gt_threshold: the % of days in each calendar
month on which DOD exceeded the threshold (12 months x 1600 lat x 3500 lon, fill -9.99).

What this script writes (small, for the web app):
  site/data/fds.json and site/data/fds.js
    - per city: 12 monthly % values for every threshold and both quality flags
      (mean of the 3x3 cells around the city, ~30 km box)
    - a regional grid over Saudi Arabia (0.2 deg, quality flag 1) for the 3D map layer

Usage
  1. Free NASA Earthdata account: https://urs.earthdata.nasa.gov  (approve "NASA GESDISC DATA ARCHIVE"
     under Applications > Authorized Apps if asked).
  2. pip install earthaccess netCDF4 numpy        (xarray/pandas are not needed)
  3a. Download + extract in one go (asks for your Earthdata login, or uses ~/.netrc):
        python fetch_modis_fds.py --download
  3b. Or, if you already downloaded the .nc files (e.g. from Earthdata Search):
        python fetch_modis_fds.py --files path/to/MYDFDS_CLM_GLB_L3_dod_gt_*.nc
  Then open site/index.html - the app picks up data/fds.js automatically.
  (Terra version: --short-name MODFDS_CLM_GLB_L3, 2000-2022.)
"""
import argparse
import base64
import glob
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LOCATIONS  # noqa: E402

REGION = {"lon_min": 34.0, "lon_max": 56.6, "lat_min": 16.0, "lat_max": 32.9}
COARSEN = 2          # 0.1 deg -> 0.2 deg for the map layer
GRID_FLAG = 1        # flag 1 is recommended over dust source regions (README)
SCALE = 0.5          # grid stored as uint8: value = round(percent / SCALE); 255 = no data
THRESH_RE = re.compile(r"dod_gt_([0-9]+(?:[._][0-9]+)?)_(?:\d{4}-\d{4}|\d{4})")
LONGNAME_RE = re.compile(rb"Greater than ([0-9]+(?:\.[0-9]+)?)")


# ----------------------------------------------------------------------------- pure helpers
def threshold_from_name(path):
    """DOD threshold of a file. Accepts 'dod_gt_0.75_', 'dod_gt_0_75_' (dots replaced on download) and
    prefixed names; when the file is readable, the variable's long_name ("... Greater than 0.2 ...") wins."""
    if os.path.isfile(path):
        try:
            with open(path, "rb") as fh:
                found = set(LONGNAME_RE.findall(fh.read(4_000_000)))
            if len(found) == 1:
                return format(float(found.pop().decode()), "g")
        except OSError:
            pass
    m = THRESH_RE.search(os.path.basename(path))
    if not m:
        raise ValueError(f"Can't read the DOD threshold from file name: {path}")
    return format(float(m.group(1).replace("_", ".")), "g")  # '1.0' -> '1', '0_25' -> '0.25'


def clean(a):
    """Mask fill values (-9.99) and anything outside 0..100 %."""
    a = np.asarray(a, dtype="float64")
    return np.where((a >= 0) & (a <= 100.0001), a, np.nan)


def city_series(field, lats, lons, lat, lon, half=1):
    """field: (12, ny, nx) percent. Mean over the (2*half+1)^2 cells around the nearest cell."""
    j = int(np.argmin(np.abs(lats - lat)))
    i = int(np.argmin(np.abs(lons - lon)))
    win = field[:, max(j - half, 0): j + half + 1, max(i - half, 0): i + half + 1]
    with np.errstate(invalid="ignore"):
        cnt = np.sum(~np.isnan(win), axis=(1, 2))
        s = np.nansum(win, axis=(1, 2))
    out = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    return [None if np.isnan(v) else round(float(v), 2) for v in out]


def region_block(field, lats, lons, factor=COARSEN):
    """Cut the Saudi region and block-average by `factor`. Returns (grid, lat_centres, lon_centres)."""
    jy = np.where((lats >= REGION["lat_min"]) & (lats < REGION["lat_max"]))[0]
    ix = np.where((lons >= REGION["lon_min"]) & (lons < REGION["lon_max"]))[0]
    sub = field[:, jy][:, :, ix]
    la, lo = lats[jy], lons[ix]
    if la[0] > la[-1]:  # make latitude ascend (south -> north)
        sub, la = sub[:, ::-1], la[::-1]
    ny, nx = (sub.shape[1] // factor) * factor, (sub.shape[2] // factor) * factor
    sub, la, lo = sub[:, :ny, :nx], la[:ny], lo[:nx]
    b = sub.reshape(sub.shape[0], ny // factor, factor, nx // factor, factor)
    with np.errstate(invalid="ignore"):
        cnt = np.sum(~np.isnan(b), axis=(2, 4))
        s = np.nansum(b, axis=(2, 4))
    g = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    return g, la.reshape(-1, factor).mean(1), lo.reshape(-1, factor).mean(1)


def encode_grid(g):
    q = np.where(np.isnan(g), 255, np.clip(np.round(g / SCALE), 0, 254)).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode()


def build_payload(per_threshold, short_name, period, sources):
    """per_threshold: {thr: {"lats", "lons", 1: field(12,ny,nx), 3: field}}"""
    thresholds = sorted(per_threshold, key=float)
    cities, grid = {}, {"flag": GRID_FLAG, "scale": SCALE, "fill": 255, "data": {}}
    for name, lat, lon, region in LOCATIONS:
        c = {"lat": lat, "lon": lon, "region": region, "flag1": {}, "flag3": {}}
        for t in thresholds:
            d = per_threshold[t]
            for f in (1, 3):
                if f in d:
                    c[f"flag{f}"][t] = city_series(d[f], d["lats"], d["lons"], lat, lon)
        cities[name] = c
    for t in thresholds:
        d = per_threshold[t]
        if GRID_FLAG not in d:
            continue
        g, la, lo = region_block(d[GRID_FLAG], d["lats"], d["lons"])
        grid.update({"lat0": round(float(la[0]), 4), "lon0": round(float(lo[0]), 4),
                     "step": round(float(la[1] - la[0]), 4), "ny": int(g.shape[1]), "nx": int(g.shape[2])})
        grid["data"][t] = encode_grid(g)
    return {
        "type": "MODIS_FDS", "product": short_name, "version": 1,
        "doi": "10.5067/0U8YH42HD3QK" if short_name.startswith("MYD") else "10.5067/5DI0OTH93I9C",
        "satellite": "Aqua (13:30 overpass)" if short_name.startswith("MYD") else "Terra (10:30 overpass)",
        "period": period, "units": "% of days in the month with dust optical depth above the threshold",
        "thresholds": thresholds, "flags": [1, 3], "cities": cities, "grid": grid,
        "source_files": [os.path.basename(s) for s in sources],
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
    }


# ----------------------------------------------------------------------------- file I/O
FLAG_RES = [re.compile(r"flag_?([13])(?!\d)"), re.compile(r"dod_?([13])_gt")]


def flag_of(name, attrs=None):
    """Quality flag (1 or 3) of a data variable. NASA's files use either the documented names
    (dod_modis_flag1_gt_threshold) or the placeholder names from the README's table (foo_dod1_gt_threshold)."""
    n = name.lower()
    for rx in FLAG_RES:
        m = rx.search(n)
        if m:
            return int(m.group(1))
    text = " ".join(str(v) for v in (attrs or {}).values()).lower()
    m = re.search(r"(?:quality\s*)?flag\s*=?\s*([13])(?!\d)", text)
    return int(m.group(1)) if m else None


def region_slices(lats, lons, margin=2):
    """Index slices covering REGION (+ a few cells of margin) in the file's own coordinate order."""
    jy = np.where((lats >= REGION["lat_min"]) & (lats < REGION["lat_max"]))[0]
    ix = np.where((lons >= REGION["lon_min"]) & (lons < REGION["lon_max"]))[0]
    if not len(jy) or not len(ix):
        raise ValueError("The file does not cover the Saudi Arabia region.")
    return (slice(max(jy.min() - margin, 0), jy.max() + margin + 1),
            slice(max(ix.min() - margin, 0), ix.max() + margin + 1))


def read_file(path):
    """Read only the Saudi Arabia window (a few MB) instead of the 1600 x 3500 global grid.
    Uses the netCDF4 library directly (only needs numpy); falls back to xarray if netCDF4 is missing."""
    try:
        from netCDF4 import Dataset
    except ImportError:
        try:
            import xarray  # noqa: F401
            return _read_file_xarray(path)
        except ImportError:
            return _read_file_ctypes(path)
    out = {}
    with Dataset(path, "r") as ds:
        ds.set_auto_maskandscale(True)
        names = list(ds.variables)
        lat_name = next(n for n in names if n.lower().startswith("lat"))
        lon_name = next(n for n in names if n.lower().startswith("lon"))
        lat_dim, lon_dim = ds.variables[lat_name].dimensions[0], ds.variables[lon_name].dimensions[0]
        lats_all = np.ma.filled(np.ma.asarray(ds.variables[lat_name][:], dtype="float64"), np.nan)
        lons_all = np.ma.filled(np.ma.asarray(ds.variables[lon_name][:], dtype="float64"), np.nan)
        sy, sx = region_slices(lats_all, lons_all)
        out["lats"], out["lons"] = lats_all[sy], lons_all[sx]
        for f in (1, 3):
            cand = [n for n in names if ds.variables[n].ndim == 3
                    and flag_of(n, {a: ds.variables[n].getncattr(a) for a in ds.variables[n].ncattrs()}) == f]
            if not cand:
                continue
            var = ds.variables[cand[0]]
            dims = var.dimensions
            if lat_dim not in dims or lon_dim not in dims:
                raise ValueError(f"{path}: {cand[0]} has dimensions {dims}, expected {lat_dim} and {lon_dim}")
            idx = tuple(sy if d == lat_dim else sx if d == lon_dim else slice(None) for d in dims)
            arr = np.ma.filled(np.ma.asarray(var[idx], dtype="float64"), np.nan)
            order = [dims.index(d) for d in dims if d not in (lat_dim, lon_dim)] + [dims.index(lat_dim), dims.index(lon_dim)]
            arr = clean(np.transpose(arr, order))
            if arr.shape[0] != 12:
                raise ValueError(f"{path}: expected 12 months, got shape {arr.shape}")
            out[f] = arr
        if 1 not in out and 3 not in out:
            raise ValueError(f"{path}: no flag1/flag3 variables found. Variables: {names}")
    return out


def _read_file_ctypes(path):
    """Last resort: read through the HDF5 C library (needs libhdf5 installed, no Python packages)."""
    from h5_ctypes_reader import H5File
    out = {}
    with H5File(path) as h:
        names = h.names()
        lat_name = next(n for n in names if n.lower().startswith("lat"))
        lon_name = next(n for n in names if n.lower().startswith("lon"))
        lats_all, lons_all = h.read(lat_name), h.read(lon_name)
        sy, sx = region_slices(lats_all, lons_all)
        out["lats"], out["lons"] = lats_all[sy], lons_all[sx]
        for name in names:
            f = flag_of(name)
            if f not in (1, 3):
                continue
            shp = h.shape(name)
            if len(shp) != 3 or shp[1:] != (len(lats_all), len(lons_all)):
                continue  # this reader expects (time, lat, lon), as NASA's files are written
            arr = h.read(name, [0, sy.start, sx.start], [shp[0], sy.stop - sy.start, sx.stop - sx.start])
            out[f] = clean(arr)
    if 1 not in out and 3 not in out:
        raise ValueError(f"{path}: no flag1/flag3 variables found.")
    return out


def _read_file_xarray(path):
    import xarray as xr
    ds = xr.open_dataset(path, mask_and_scale=True, decode_times=False)
    lat_name = next(n for n in ds.variables if n.lower().startswith("lat"))
    lon_name = next(n for n in ds.variables if n.lower().startswith("lon"))
    lat_dim, lon_dim = ds[lat_name].dims[0], ds[lon_name].dims[0]
    lats_all = np.asarray(ds[lat_name].values, "float64")
    lons_all = np.asarray(ds[lon_name].values, "float64")
    sy, sx = region_slices(lats_all, lons_all)
    out = {"lats": lats_all[sy], "lons": lons_all[sx]}
    for f in (1, 3):
        names = [n for n in ds.data_vars if ds[n].ndim == 3 and flag_of(n, ds[n].attrs) == f]
        if not names:
            continue
        da = ds[names[0]].isel({lat_dim: sy, lon_dim: sx})
        other = [d for d in da.dims if d not in (lat_dim, lon_dim)]
        arr = clean(da.transpose(*other, lat_dim, lon_dim).values)
        if arr.shape[0] != 12:
            raise ValueError(f"{path}: expected 12 months, got shape {arr.shape}")
        out[f] = arr
    if 1 not in out and 3 not in out:
        raise ValueError(f"{path}: no flag1/flag3 variables found. Variables: {list(ds.data_vars)}")
    ds.close()
    return out


def download(short_name, thresholds, dest):
    import earthaccess
    earthaccess.login(strategy="all")  # ~/.netrc, env vars, or interactive prompt
    results = earthaccess.search_data(short_name=short_name, version="1")
    if not results:
        raise SystemExit(f"No granules found for {short_name}.")
    keep = []
    for g in results:
        links = g.data_links()
        name = os.path.basename(links[0]) if links else ""
        try:
            t = threshold_from_name(name)
        except ValueError:
            continue
        if not thresholds or t in thresholds:
            keep.append(g)
    print(f"Downloading {len(keep)} of {len(results)} files to {dest} (each file is large, please wait)...")
    os.makedirs(dest, exist_ok=True)
    return [str(p) for p in earthaccess.download(keep, local_path=dest)]


def write_outputs(payload, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(payload, separators=(",", ":"))
    (out_dir / "fds.json").write_text(txt)
    (out_dir / "fds.js").write_text(f"window.DUST_FDS = {txt};\n")
    print(f"Wrote {out_dir/'fds.json'} and {out_dir/'fds.js'} ({len(txt)/1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="download the files with earthaccess")
    ap.add_argument("--files", nargs="*", help="already-downloaded .nc files (globs ok)")
    ap.add_argument("--short-name", default="MYDFDS_CLM_GLB_L3")
    ap.add_argument("--thresholds", nargs="*", default=None, help="subset, e.g. 0.25 0.5 1 2 (default: all 8)")
    ap.add_argument("--dest", default="../data/modis_fds")
    ap.add_argument("--out", default="../site/data")
    a = ap.parse_args()

    if a.download:
        files = download(a.short_name, set(a.thresholds or []), a.dest)
    elif a.files:
        files = [f for pat in a.files for f in glob.glob(pat)]
    else:
        ap.error("use --download or --files")
    if not files:
        raise SystemExit("No files to read.")

    per_threshold = {}
    for f in sorted(files):
        t = threshold_from_name(f)
        if a.thresholds and t not in a.thresholds:
            continue
        print(f"Reading {os.path.basename(f)} (DOD > {t})")
        per_threshold[t] = read_file(f)
    m = re.search(r"_(\d{4}-\d{4})\.nc", os.path.basename(files[0]))
    payload = build_payload(per_threshold, a.short_name, m.group(1) if m else "", files)
    for name in ("Riyadh", "Al-Ahsa", "Jeddah"):
        row = payload["cities"][name]["flag1"].get("1") or next(iter(payload["cities"][name]["flag1"].values()))
        print(f"  {name:8s} flag1, monthly %:", row)
    write_outputs(payload, a.out)


if __name__ == "__main__":
    main()
