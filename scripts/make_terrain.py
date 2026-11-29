"""Build an approximate 3D relief model of Saudi Arabia and its surroundings.

No DEM could be downloaded in the build environment, so elevation is modelled
from the major landforms (Hejaz/Asir escarpment, Najd plateau tilting east,
Tuwaiq escarpment, lava fields, sand seas, Zagros, Jordan rift ...).
It is a representative relief for visualisation, NOT survey elevation data.

Output: ../site/data/terrain.json with base64 int16 heights (m) and uint8
land-cover classes on a regular lon/lat grid.
  classes: 0 sea, 1 gravel plain, 2 sand sea, 3 mountain/rock, 4 lava field (harrat),
           5 sabkha (salt flat), 6 farmland/oasis, 7 Saudi-border-free land (neighbours, same palette)
"""
import base64
import json
import sys

import numpy as np
from matplotlib.path import Path

LON0, LON1, LAT0, LAT1, STEP = 34.0, 56.5, 16.0, 32.8, 0.075
RNG = np.random.default_rng(42)

KSA = [[34.96,29.36],[36.07,29.19],[36.5,29.5],[36.75,29.87],[37.5,30.0],[37.67,30.34],[38.0,30.5],[37.0,31.5],[39.0,32.0],[39.2,32.16],[40.4,31.95],[41.44,31.37],[42.08,31.11],[44.71,29.18],[46.55,29.1],[47.46,29.0],[47.71,28.53],[48.42,28.55],[48.81,27.69],[49.3,27.46],[49.47,27.11],[50.15,26.69],[50.21,26.28],[50.11,25.94],[50.24,25.61],[50.53,25.33],[50.66,24.99],[50.81,24.75],[51.11,24.56],[51.39,24.63],[51.58,24.25],[51.62,24.01],[52.0,23.0],[55.01,22.5],[55.21,22.71],[55.67,22.0],[55.0,20.0],[52.0,19.0],[49.12,18.62],[48.18,18.17],[47.47,17.12],[47.0,16.95],[46.75,17.28],[46.37,17.23],[45.4,17.33],[45.22,17.43],[44.06,17.41],[43.79,17.32],[43.38,17.58],[43.12,17.09],[43.22,16.67],[42.78,16.35],[42.65,16.77],[42.35,17.08],[42.27,17.47],[41.75,17.83],[41.22,18.67],[40.94,19.49],[40.25,20.17],[39.8,20.34],[39.14,21.29],[39.02,21.99],[38.49,23.69],[38.02,24.08],[37.48,24.29],[37.15,24.86],[37.21,25.08],[36.93,25.6],[36.64,25.83],[36.25,26.57],[35.64,27.38],[35.13,28.06],[34.63,28.06],[34.79,28.61],[34.83,28.96],[34.96,29.36]]

SAUDI_RED_SEA_COAST = [[34.97,29.52],[34.96,29.36],[34.83,28.96],[34.79,28.61],[34.63,28.06],[35.13,28.06],[35.64,27.38],[36.25,26.57],[36.64,25.83],[36.93,25.6],[37.21,25.08],[37.15,24.86],[37.48,24.29],[38.02,24.08],[38.49,23.69],[39.02,21.99],[39.14,21.29],[39.8,20.34],[40.25,20.17],[40.94,19.49],[41.22,18.67],[41.75,17.83],[42.27,17.47],[42.35,17.08],[42.65,16.77],[42.78,16.35],[42.75,15.6],[42.85,15.1],[43.0,14.4],[43.25,13.6],[43.45,12.7]]
AFRICA_COAST = [[43.2,12.55],[42.4,13.2],[41.6,13.9],[40.8,14.7],[40.0,15.3],[39.45,15.6],[39.0,16.4],[38.6,17.5],[38.3,18.1],[37.6,18.8],[37.25,19.6],[37.3,20.5],[37.05,21.3],[36.9,22.0],[36.4,22.6],[35.8,23.4],[35.5,24.0],[34.95,25.1],[34.3,26.1],[33.95,26.8],[33.8,27.3],[33.5,27.8]]
SINAI_EAST = [[34.25,27.73],[34.33,27.9],[34.45,28.2],[34.52,28.5],[34.66,28.97],[34.9,29.49]]
RED_SEA = SAUDI_RED_SEA_COAST + [[43.3,12.0],[43.0,12.0]] + AFRICA_COAST + [[33.5,27.5]] + SINAI_EAST + [[34.97,29.55]]

GULF = [[48.42,28.55],[48.81,27.69],[49.3,27.46],[49.47,27.11],[50.15,26.69],[50.21,26.28],[50.11,25.94],[50.24,25.61],[50.53,25.33],[50.66,24.99],[50.81,24.75],
        [50.85,25.4],[51.0,25.95],[51.22,26.15],[51.45,25.85],[51.6,25.3],[51.62,24.9],[51.45,24.55],[51.6,24.3],[52.0,24.05],[52.6,24.2],[53.5,24.1],[54.4,24.45],[55.0,24.9],[55.3,25.27],[55.6,25.6],[55.95,25.8],[56.1,26.1],[56.35,26.38],
        [56.6,26.5],[56.3,27.0],[56.27,27.18],[55.5,26.75],[54.8,26.5],[53.7,26.7],[52.6,27.4],[51.4,27.9],[50.85,28.9],[50.3,29.6],[49.6,30.0],[48.9,30.4],[48.5,29.95],[48.0,29.95],[47.75,29.4],[48.0,29.35],[48.1,29.0],[48.42,28.55]]
GULF_OF_OMAN = [[56.6,26.5],[56.6,24.5],[56.4,24.9],[56.37,25.6],[56.4,26.2]]
ARABIAN_SEA = [[51.0,15.1],[52.2,15.6],[52.8,16.3],[53.6,16.75],[54.1,17.0],[54.7,17.0],[55.3,17.6],[55.9,17.9],[56.6,18.3],[57.2,18.6],[57.2,14.5],[51.0,14.5]]
MEDITERRANEAN = [[33.5,31.05],[34.22,31.3],[34.48,31.58],[34.75,32.1],[34.9,32.5],[34.96,32.9],[33.5,32.9]]
DEAD_SEA = [[35.4,31.05],[35.55,31.05],[35.6,31.75],[35.5,31.78],[35.42,31.4]]
IRAN = [[48.9,30.4],[49.6,30.0],[50.3,29.6],[50.85,28.9],[51.4,27.9],[52.6,27.4],[53.7,26.7],[54.8,26.5],[55.5,26.75],[56.27,27.18],[56.6,26.9],[57.5,26.9],[57.5,33.5],[47.6,33.5],[47.6,31.5],[48.6,30.9]]
MESOPOTAMIA = [[47.6,31.5],[48.6,30.9],[48.9,30.4],[48.5,29.95],[48.0,29.95],[47.5,30.1],[46.5,30.6],[45.4,31.4],[44.4,32.2],[44.0,33.5],[47.6,33.5]]
BAHRAIN = [[50.45,25.8],[50.62,25.8],[50.66,26.25],[50.45,26.25]]

TUWAIQ = [[45.0,27.2],[45.6,26.0],[46.2,25.0],[46.45,24.2],[46.25,23.2],[45.9,22.2],[45.6,21.0],[45.3,20.2]]
DAHNA = [[44.3,28.6],[45.0,27.9],[45.8,26.9],[46.6,25.8],[47.3,24.6],[47.7,23.4],[48.0,22.2]]
HARRAT = [  # lon, lat, rx, ry (deg), extra height (m)
    (39.9, 23.0, 0.35, 1.25, 250), (40.1, 25.6, 0.55, 0.55, 300), (37.7, 26.9, 0.45, 0.6, 250),
    (41.3, 22.9, 0.35, 0.45, 200), (37.5, 31.3, 1.0, 0.7, 150), (40.6, 26.6, 0.35, 0.3, 150),
    (39.3, 26.2, 0.3, 0.35, 150), (36.9, 28.6, 0.3, 0.3, 120),
]
OASES = [(49.6, 25.4, 0.22, 0.25), (43.9, 26.3, 0.25, 0.2), (45.4, 20.45, 0.25, 0.12), (39.9, 30.0, 0.25, 0.18),
         (38.2, 28.2, 0.2, 0.2), (41.7, 27.5, 0.15, 0.15), (46.7, 24.65, 0.12, 0.12), (44.2, 17.55, 0.15, 0.1),
         (48.2, 30.3, 0.4, 0.25), (47.8, 30.6, 0.4, 0.3)]


def value_noise(shape, scale, rng):
    """Smooth value noise by bicubic-ish upsampling of a coarse random grid."""
    ny, nx = shape
    gy, gx = int(ny / scale) + 3, int(nx / scale) + 3
    g = rng.standard_normal((gy, gx))
    y = np.linspace(0, gy - 3, ny)
    x = np.linspace(0, gx - 3, nx)
    yi, xi = np.floor(y).astype(int), np.floor(x).astype(int)
    fy, fx = y - yi, x - xi
    sy, sx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
    a = g[yi][:, xi]; b = g[yi][:, xi + 1]; c = g[yi + 1][:, xi]; d = g[yi + 1][:, xi + 1]
    top = a + (b - a) * sx[None, :]
    bot = c + (d - c) * sx[None, :]
    return top + (bot - top) * sy[:, None]


def fbm(shape, base_scale, octaves, rng, gain=0.5):
    out = np.zeros(shape)
    amp, sc, tot = 1.0, base_scale, 0.0
    for _ in range(octaves):
        out += amp * value_noise(shape, max(sc, 1.5), rng)
        tot += amp
        amp *= gain
        sc /= 2
    return out / tot


def dist_to_polyline_km(lon, lat, line):
    """Approximate distance (km) from each grid point to a polyline."""
    pts = np.array(line)
    best = np.full(lon.shape, np.inf)
    coslat = np.cos(np.deg2rad(lat))
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        dx, dy = x2 - x1, y2 - y1
        L2 = dx * dx + dy * dy
        t = np.clip(((lon - x1) * dx + (lat - y1) * dy) / L2, 0, 1)
        px, py = x1 + t * dx, y1 + t * dy
        d = np.hypot((lon - px) * coslat, lat - py) * 111.0
        best = np.minimum(best, d)
    return best


def inside(poly, lon, lat):
    return Path(np.array(poly)).contains_points(np.c_[lon.ravel(), lat.ravel()]).reshape(lon.shape)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def main(out="../site/data/terrain.json"):
    lons = np.arange(LON0, LON1 + 1e-9, STEP)
    lats = np.arange(LAT0, LAT1 + 1e-9, STEP)
    lon, lat = np.meshgrid(lons, lats)  # rows = lat (south -> north)
    shape = lon.shape

    sea = np.zeros(shape, bool)
    for poly in (RED_SEA, GULF, GULF_OF_OMAN, ARABIAN_SEA, MEDITERRANEAN, DEAD_SEA):
        sea |= inside(poly, lon, lat)
    sea &= ~inside(BAHRAIN, lon, lat)
    land = ~sea

    # --- distances
    d_redsea = dist_to_polyline_km(lon, lat, SAUDI_RED_SEA_COAST)
    d_africa = dist_to_polyline_km(lon, lat, AFRICA_COAST)
    gulf_coast = GULF[:-1]
    d_gulf = dist_to_polyline_km(lon, lat, gulf_coast)
    iran_coast = [p for p in GULF if p[1] > 26.4 and p[0] > 50.2 and not (p[0] < 51.5 and p[1] < 26.3)]
    iran_coast = [[56.3,27.0],[56.27,27.18],[55.5,26.75],[54.8,26.5],[53.7,26.7],[52.6,27.4],[51.4,27.9],[50.85,28.9],[50.3,29.6],[49.6,30.0],[48.9,30.4]]
    d_iran = dist_to_polyline_km(lon, lat, iran_coast)

    # --- base: Arabian platform tilts down to the east and south-east
    base = 950 * np.clip((50.8 - lon) / (50.8 - 41.0), 0, 1) ** 1.15
    base = np.where(lon < 41, 950 + (41 - lon) * 20, base)
    # Rub' al Khali lower in the east
    rub = smoothstep(23.5, 20.5, lat) * smoothstep(45.0, 50.0, lon)
    base = base * (1 - 0.55 * rub) + 80 * rub
    # northern plateau (Jordan/Iraq western desert) ~700-900 m, Mesopotamia low
    base = np.where(lat > 29, np.maximum(base, 750 * np.clip((46.5 - lon) / 7.5, 0, 1)), base)

    # --- Hejaz / Asir escarpment along the Red Sea (Saudi side)
    crest = np.interp(lat, [16.0, 17.5, 18.3, 19.5, 21.0, 22.5, 24.5, 26.5, 28.0, 29.5, 31],
                      [2300, 2600, 2900, 2300, 2100, 1700, 1500, 1400, 2000, 1500, 1100])
    rise = smoothstep(8, 70, d_redsea)
    fall = np.exp(-np.clip(d_redsea - 70, 0, None) / 130)
    hejaz = crest * rise * fall
    hejaz = np.where(lon > 34.5, hejaz, 0)
    # African Red Sea hills, Sinai massif
    af = 1300 * smoothstep(8, 60, d_africa) * np.exp(-np.clip(d_africa - 60, 0, None) / 120) * (lon < 38.5) * (lat > 17)
    sinai = 2100 * np.exp(-(((lon - 33.95) / 0.45) ** 2 + ((lat - 28.6) / 0.5) ** 2))
    # Yemen highlands / Hadramawt
    yemen = 2300 * smoothstep(17.8, 16.2, lat) * np.exp(-((lon - 44.2) / 1.3) ** 2)
    hadramawt = 900 * smoothstep(17.5, 16.0, lat) * smoothstep(46.5, 48.0, lon) * smoothstep(52.5, 51.0, lon)
    dhofar = 1000 * np.exp(-(((lon - 54.0) / 0.9) ** 2 + ((lat - 17.25) / 0.25) ** 2))
    hajar = 1600 * np.exp(-(((lon - 56.9) / 0.6) ** 2 + ((lat - 24.2) / 1.1) ** 2))
    # Zagros folds (Iran)
    folds = 0.72 + 0.28 * np.sin((lon * 0.62 + lat * 0.78) * 14.0 + 2.0 * fbm(lon.shape, 6, 3, RNG))
    iran = inside(IRAN, lon, lat)
    zagros = 1700 * smoothstep(15, 160, d_iran) * folds * iran
    mesop = inside(MESOPOTAMIA, lon, lat)
    # Jordan rift and plateau
    rift = -700 * np.exp(-((lon - 35.5) / 0.12) ** 2) * smoothstep(29.4, 30.2, lat)
    jordan_hi = 500 * np.exp(-((lon - 35.75) / 0.35) ** 2) * smoothstep(29.3, 30.0, lat)

    elev = base + hejaz + af + sinai + yemen + hadramawt + dhofar + hajar + zagros + rift + jordan_hi
    elev = np.where(mesop, np.minimum(elev, 20 + 8 * np.clip(d_gulf, 0, 400) / 10), elev)

    # Tuwaiq escarpment: steep west-facing scarp, gentle dip slope to the east
    tl = np.array(TUWAIQ)
    tuw_lon = np.interp(lat, tl[::-1, 1], tl[::-1, 0])
    within = (lat > 20.0) & (lat < 27.4)
    dx_km = (lon - tuw_lon) * 111 * np.cos(np.deg2rad(lat))
    tuw = np.where(dx_km >= 0, 300 * np.exp(-dx_km / 70), 300 * np.exp(-(dx_km / 6) ** 2))
    elev += np.where(within, tuw, 0)
    # Aja & Salma mountains (Hail)
    for lo, la, h, s in [(41.4, 27.65, 600, 0.22), (42.25, 27.2, 450, 0.18), (38.6, 29.0, 500, 0.3), (36.0, 28.4, 700, 0.35)]:
        elev += h * np.exp(-(((lon - lo) / s) ** 2 + ((lat - la) / (s * 1.6)) ** 2))

    # roughness: more in mountains
    rough = fbm(shape, 18, 5, RNG)
    zag_smooth = 1800 * smoothstep(15, 140, d_iran) * iran
    mountain = np.clip((hejaz + af + sinai + yemen + zag_smooth + hajar + dhofar) / 1500, 0, 1)
    mountain = np.where(mountain > 0.05, mountain + 0.3 * fbm(shape, 5, 4, RNG), mountain)
    elev += rough * (60 + 380 * mountain)

    # --- land cover
    cls = np.ones(shape, np.uint8)
    cls[mountain > 0.45] = 3

    edge = fbm(shape, 5, 4, RNG, gain=0.55)

    def ellipse(lo, la, rx, ry, amp=0.55):
        return ((lon - lo) / rx) ** 2 + ((lat - la) / ry) ** 2 <= 1 + amp * edge

    # sand seas with dunes
    nafud = ellipse(41.4, 28.35, 1.7, 0.6) | ellipse(39.9, 28.9, 0.8, 0.35)
    dahna = dist_to_polyline_km(lon, lat, DAHNA) < 20 * (1 + 0.7 * edge)
    rubk = ellipse(50.3, 20.3, 5.4, 2.7) & (lat < 23.2) & ~(ellipse(55.6, 22.8, 0.8, 0.8))
    jafurah = ellipse(49.6, 24.4, 0.45, 1.0)
    wahiba = ellipse(56.3, 19.2, 0.6, 0.8)
    sand = (nafud | dahna | rubk | jafurah | wahiba) & (mountain < 0.4)
    dunes_long = np.abs(np.sin((lon * 0.9 - lat * 0.45) * 55 + fbm(shape, 6, 3, RNG) * 3))  # linear dunes
    dunes_star = fbm(shape, 2.5, 3, RNG)
    elev += np.where(sand, 45 * dunes_long + 70 * dunes_star * rubk, 0)
    cls[sand] = 2

    harr_mask = np.zeros(shape, bool)
    for lo, la, rx, ry, hgt in HARRAT:
        m = ((lon - lo) / rx) ** 2 + ((lat - la) / ry) ** 2
        mm = m <= 1 + 0.7 * fbm(shape, 3, 4, RNG, gain=0.6)
        elev += np.where(mm, hgt * (1 - np.clip(m, 0, 1)) ** 0.5, 0)
        harr_mask |= mm
    cls[harr_mask] = 4

    sabkha = land & (((d_gulf < 18) & (elev < 120) & (lon > 47)) | ellipse(52.2, 23.75, 0.75, 0.3) | (ellipse(50.4, 24.6, 0.35, 0.25)))
    cls[sabkha & ~sand] = 5
    elev = np.where(sabkha, np.minimum(elev, 25), elev)

    farm = np.zeros(shape, bool)
    for lo, la, rx, ry in OASES:
        farm |= (((lon - lo) / rx) ** 2 + ((lat - la) / ry) ** 2 <= 1) & (fbm(shape, 1.6, 2, RNG) > -0.1)
    # Nile? (out of frame) ; Mesopotamia marsh farmland near Shatt al-Arab included above
    cls[farm & land] = 6

    # coastal lowlands: taper elevation to the shoreline
    d_any = np.minimum(np.minimum(d_redsea, d_africa), d_gulf)
    elev = np.where(land, elev * smoothstep(0, 25, d_any) + 3, elev)
    elev = np.where(land, np.clip(elev, 2, 3600), elev)
    # Dead sea basin below sea level stays as water; rift floor may go negative on land
    elev = np.where(land & (np.abs(lon - 35.5) < 0.15) & (lat > 29.6), np.minimum(elev, -100 + 50 * rough), elev)

    # sea depth (negative), deeper away from the coast; Red Sea deep axial trough, Gulf shallow
    depth_rs = -np.minimum(1600, 25 * np.minimum(d_redsea, d_africa))
    depth_gulf = -np.minimum(90, 1.2 * np.minimum(d_gulf, d_iran))
    depth_other = -np.minimum(2500, 20 * d_any)
    in_rs = inside(RED_SEA, lon, lat)
    in_gulf = inside(GULF, lon, lat)
    depth = np.where(in_rs, depth_rs, np.where(in_gulf, depth_gulf, depth_other))
    elev = np.where(sea, depth, elev)
    cls[sea] = 0

    # Saudi mask (for dimming neighbours slightly)
    ksa = inside(KSA, lon, lat)
    data = {
        "lon0": LON0, "lat0": LAT0, "step": STEP, "nx": int(shape[1]), "ny": int(shape[0]),
        "h": base64.b64encode(np.round(elev).astype("<i2").tobytes()).decode(),
        "c": base64.b64encode(cls.tobytes()).decode(),
        "ksa": base64.b64encode(np.packbits(ksa.ravel()).tobytes()).decode(),
        "border": KSA,
        "note": "Approximate relief modelled from major landforms; not survey elevation data.",
    }
    with open(out, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    from build_data_js import main as build_js
    build_js(str(__import__("pathlib").Path(out).parent))
    print(f"grid {shape[1]}x{shape[0]}  land {land.mean():.0%}  elev range {elev[land].min():.0f}..{elev[land].max():.0f} m  -> {out}")

    if "--preview" in sys.argv:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LightSource
        pal = np.array([[40, 90, 150], [214, 190, 150], [226, 168, 102], [150, 118, 92], [70, 62, 58], [232, 226, 210], [110, 150, 80]]) / 255
        rgb = pal[cls]
        ls = LightSource(azdeg=225, altdeg=35)
        shade = ls.hillshade(np.where(sea, 0, elev), vert_exag=6, dx=8000, dy=8000)
        img = rgb * (0.45 + 0.75 * shade[..., None])
        img = np.clip(img, 0, 1)
        plt.figure(figsize=(12, 9))
        plt.imshow(img, origin="lower", extent=[LON0, LON1, LAT0, LAT1])
        for poly in (KSA, RED_SEA, GULF):
            b = np.array(poly)
            plt.plot(b[:, 0], b[:, 1], "-", lw=0.6)
        plt.savefig("/tmp/terrain_preview.png", dpi=90, bbox_inches="tight")
        print("preview /tmp/terrain_preview.png")


if __name__ == "__main__":
    main()
