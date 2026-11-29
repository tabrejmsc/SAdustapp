"""Generate a SIMULATED sample dataset in NASA POWER daily format.

Used only because NASA POWER was unreachable from the build environment.
Same columns and units as fetch_nasa_power.py output, so the real data can be
dropped in later with no code changes.

The simulation is climatology-based and physically motivated:
  * seasonal temperature / humidity / pressure cycles per city (elevation, coast)
  * spring frontal storms and the summer Shamal raise wind, with a pressure
    rise and north-westerly shift on the event day
  * winter frontal rain wets the soil, raising the wind needed to lift dust
  * dust optical depth grows with (max wind - erosion threshold)^2, carries
    over to the next day, and sits on a summer-haze background
It is NOT observed data.

With --tune-to fds.json the dust part of AOD is rescaled month by month so each city's share of
dust-storm days (AOD >= 1) matches NASA's MODIS dust-storm frequency climatology (2003-2022).
"""
import numpy as np
import pandas as pd

from common import LOCATIONS

RNG = np.random.default_rng(20261117)

# per-city climate knobs
CLIMATE = {
    #            PS    Tmean Tamp  RH  RHamp wind  spring shamal suscept rain/yr range coast
    "Riyadh":   (94.6, 27.0, 10.5, 25, 16,  3.3,  1.3,  1.0,  1.10, 22, 13.5, 0),
    "Buraidah": (93.8, 25.5, 11.0, 28, 18,  3.4,  1.3,  0.8,  1.10, 22, 14.0, 0),
    "Hail":     (91.6, 22.5, 11.5, 32, 18,  3.5,  1.2,  0.5,  0.95, 25, 14.5, 0),
    "Sakaka":   (94.4, 22.0, 12.0, 33, 18,  3.8,  1.3,  0.6,  1.05, 20, 14.0, 0),
    "Tabuk":    (92.1, 22.5, 10.5, 30, 15,  3.3,  1.0,  0.3,  0.75, 12, 15.0, 0),
    "Dammam":   (100.9, 27.0, 9.5, 55, 10,  4.0,  0.8,  1.2,  0.75, 18,  9.5, 1),
    "Al-Ahsa":  (99.6, 27.5, 10.0, 35, 15,  3.8,  1.0,  1.1,  1.20, 15, 13.0, 0),
    "Jeddah":   (100.9, 28.8, 4.5, 60,  6,  3.6,  0.4,  0.2,  0.45, 10,  8.5, 1),
    "Najran":   (87.3, 25.0, 6.5, 25, 10,  3.1,  0.9,  0.6,  1.35, 18, 15.0, 0),
}


def gauss(doy, center, width):
    d = (doy - center + 182.5) % 365 - 182.5
    return np.exp(-0.5 * (d / width) ** 2)


def simulate_city(name, lat, lon, region, dates, target=None):
    (ps0, tmean, tamp, rh0, rhamp, w0, spring, shamal, susc,
     rain_days, trange, coast) = CLIMATE[name]
    n = len(dates)
    doy = dates.dayofyear.values.astype(float)
    season = np.sin(2 * np.pi * (doy - 110) / 365.25)  # +1 ~ late July, -1 ~ late Jan

    # --- synoptic wind events (fronts in winter/spring, Shamal in summer)
    w_season = w0 + spring * 1.0 * gauss(doy, 100, 38) + shamal * 0.8 * gauss(doy, 170, 25)
    p_event = 0.012 + 0.055 * (spring * gauss(doy, 100, 42) + 0.55 * shamal * gauss(doy, 170, 28))
    event = np.zeros(n)
    i = 0
    while i < n:
        if RNG.random() < p_event[i]:
            dur = RNG.integers(1, 4)
            peak = min(RNG.gamma(2.0, 1.8), 9.0)
            for k in range(dur):
                if i + k < n:
                    event[i + k] = max(event[i + k], peak * (1.0 - 0.3 * k))
            i += dur
        else:
            i += 1
    pre_event = np.r_[event[1:], 0] > 0.5  # day before an event starts
    pre_event &= event < 0.5

    # --- rain: winter/spring, more likely on frontal days
    rain_season = np.clip(0.55 + 0.45 * np.cos(2 * np.pi * (doy - 15) / 365.25), 0, None) ** 2
    if name == "Najran":
        rain_season = 0.3 + 0.7 * gauss(doy, 100, 40) + 0.4 * gauss(doy, 215, 25)
    if name == "Jeddah":
        rain_season = gauss(doy, 345, 40)
    p_rain = rain_days / 365 * rain_season / rain_season.mean()
    winter_front = (event > 0) & (gauss(doy, 50, 60) > 0.4)
    p_rain = np.where(winter_front, p_rain * 3.5, p_rain)
    rain = np.where(RNG.random(n) < p_rain, RNG.exponential(5.0, n), 0.0)
    rain = np.round(rain, 2)

    # --- soil wetness
    g_dry = 0.13 if coast else 0.08
    gwet = np.empty(n)
    g = g_dry
    for t in range(n):
        g = g_dry + (g - g_dry) * 0.86 + 0.018 * rain[t]
        g = min(g, 0.65)
        gwet[t] = g + RNG.normal(0, 0.004)
    gwet = np.clip(gwet, 0.02, 0.7)

    # --- wind
    wmean = w_season + 0.45 * event + RNG.gamma(4, 0.25, n) - 1.0
    wmean = np.clip(wmean, 0.6, None)
    wmax = wmean * (1.45 + RNG.normal(0, 0.08, n)) + 0.3 * event + RNG.gamma(2, 0.35, n)
    prevailing = 300 if name in ("Jeddah", "Tabuk") else (330 if coast else 340)
    wd = prevailing + RNG.normal(0, 55, n)
    wd = np.where(event > 0, 315 + RNG.normal(0, 25, n), wd)
    wd = np.where(pre_event, 160 + RNG.normal(0, 30, n), wd)
    wd = np.mod(wd, 360)

    # --- temperature
    anom = np.zeros(n)
    for t in range(1, n):
        anom[t] = 0.8 * anom[t - 1] + RNG.normal(0, 1.0)
    t2m = tmean + tamp * season + anom + 1.6 * pre_event - 1.8 * (event > 0) * (season < 0.3)
    rng_today = trange - 0.08 * (rh0 - 30) * 0 - 4.0 * (rain > 1) + RNG.normal(0, 1.2, n)
    rng_today = np.clip(rng_today, 3, 20)
    tmax = t2m + rng_today / 2
    tmin = t2m - rng_today / 2

    # --- humidity
    rh = rh0 - rhamp * season + RNG.normal(0, 5, n) + 18 * (rain > 1) - 5 * (event > 0) * (1 - 0.5 * coast)
    rh = np.clip(rh, 3, 98)
    es = 0.6108 * np.exp(17.27 * t2m / (t2m + 237.3))

    # --- pressure: seasonal + AR anomaly, dip before fronts, jump on event day
    p_anom = np.zeros(n)
    for t in range(1, n):
        p_anom[t] = 0.75 * p_anom[t - 1] + RNG.normal(0, 0.12)
    ps = ps0 - 0.55 * season + p_anom - 0.35 * pre_event + 0.06 * event
    ps = np.round(ps, 2)
    e = rh / 100 * es
    qv = 622 * e / (ps - 0.378 * e)

    # --- dust optical depth
    u_thresh = 6.7 + 30 * (gwet - g_dry) + 1.5 * (rh > 60) + 2.5 * (rain > 1)
    excess = np.clip(wmax - u_thresh, 0, None)
    emission = susc * excess ** 2 * (1.0 + 0.25 * np.cos(np.deg2rad(wd - 315)))
    bg = (0.20 + 0.18 * gauss(doy, 190, 50)) * np.exp(RNG.normal(0, 0.18, n))
    dust = np.zeros(n)
    for t in range(n):
        prev = dust[t - 1] if t else 0.0
        transported = RNG.exponential(0.05) * (1 + 2 * gauss(doy[t], 120, 60))
        dust[t] = 0.40 * prev + 3.0 * (1 - np.exp(-0.035 * emission[t])) + transported
    if target is not None:
        dust = tune_to_target(dust, bg, dates.month.values, target)
    aod = bg + dust
    # keep extreme days physical (MERRA-2 daily AOD rarely exceeds ~4); monotonic above 1.5,
    # so which days pass AOD >= 1 is unchanged
    aod = np.where(aod > 1.5, 1.5 + 2.5 * np.tanh((aod - 1.5) / 2.5), aod)
    aod = np.round(aod, 3)

    # --- radiation (reduced by aerosol and rain clouds)
    clear = 5.6 + 2.2 * np.sin(2 * np.pi * (doy - 80) / 365.25) - 0.04 * (lat - 24)
    sw = clear * np.exp(-0.22 * aod) * np.where(rain > 1, 0.65, 1.0) * (1 + RNG.normal(0, 0.03, n))

    return pd.DataFrame({
        "DATE": dates.strftime("%Y-%m-%d"),
        "LOCATION": name, "REGION": region, "LAT": lat, "LON": lon,
        "T2M": np.round(t2m, 2), "T2M_MAX": np.round(tmax, 2), "T2M_MIN": np.round(tmin, 2),
        "RH2M": np.round(rh, 2), "QV2M": np.round(qv, 2),
        "WS10M": np.round(wmean, 2), "WS10M_MAX": np.round(wmax, 2), "WD10M": np.round(wd, 1),
        "PS": ps, "PRECTOTCORR": rain, "GWETTOP": np.round(gwet, 3),
        "ALLSKY_SFC_SW_DWN": np.round(sw, 2), "AOD_55": aod,
    })


def tune_to_target(dust, bg, months, target, threshold=1.0):
    """Scale the dust part of AOD month by month so that the share of days with AOD >= threshold
    equals `target[m-1]` (e.g. NASA MODIS dust-storm frequency for that city and month).
    Weather stays as simulated; only how much dust a given day carries is rescaled."""
    dust = dust.copy()
    for m in range(1, 13):
        idx = np.where(months == m)[0]
        n, k = len(idx), int(round(target[m - 1] * len(idx)))
        raw = np.maximum(dust[idx], 1e-6)
        need = (threshold - bg[idx]) / raw              # scale at which each day reaches the threshold
        order = np.sort(need)
        if k <= 0:
            sc = max(order[0] * 0.8, 0.0)
        elif k >= n:
            sc = order[-1] * 1.05
        else:
            sc = 0.5 * (order[k - 1] + order[k])
        dust[idx] = raw * min(max(sc, 0.0), 40.0)
    return dust


def load_targets(fds_path, thr="0.75", flag=1):
    """Monthly target frequencies (0-1) per city from fds.json written by fetch_modis_fds.py."""
    import json
    f = json.load(open(fds_path))
    out = {}
    for name, c in f["cities"].items():
        row = c[f"flag{flag}"].get(thr)
        if row and all(v is not None for v in row):
            out[name] = np.array(row, dtype=float) / 100.0
    return out, {"product": f.get("product"), "doi": f.get("doi"), "period": f.get("period"), "threshold": thr, "flag": flag}


def main(out="../data/saudi_dust_sample_SIMULATED.csv", fds_path=None, thr="0.75", flag=1):
    dates = pd.date_range("2021-01-01", "2024-12-31", freq="D")
    targets, meta = ({}, None) if not fds_path else load_targets(fds_path, thr, flag)
    if meta:
        print(f"Tuning dust seasons to {meta['product']} DOD > {thr}, flag {flag} ({len(targets)} cities)")
    df = pd.concat([simulate_city(n, la, lo, r, dates, targets.get(n)) for n, la, lo, r in LOCATIONS], ignore_index=True)
    if meta:
        import json
        with open(out.replace(".csv", "_tuning.json"), "w") as fh:
            json.dump(meta, fh)
    df.to_csv(out, index=False)
    print(f"Saved {len(df):,} rows to {out}")
    return df


if __name__ == "__main__":
    import sys
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="../data/saudi_dust_sample_SIMULATED.csv")
    ap.add_argument("--tune-to", help="fds.json from fetch_modis_fds.py: match each city's monthly dust frequency")
    ap.add_argument("--threshold", default="0.75", help="MODIS DOD threshold to match (default 0.75 ~ total AOD >= 1)")
    ap.add_argument("--flag", type=int, default=1)
    a = ap.parse_args()
    main(a.out, a.tune_to, a.threshold, a.flag)
