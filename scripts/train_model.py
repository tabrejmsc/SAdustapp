"""Train and evaluate dust-storm models, then export them for the web app.

Usage:
    python train_model.py ../data/saudi_dust_sample_SIMULATED.csv ../site/data
    python train_model.py ../data/nasa_power_saudi.csv ../site/data      # real NASA data

Time-based split (no shuffling, so the test year is truly unseen):
    training years: all but the last -> alert threshold = max F1 on out-of-fold predictions
                                        (3 folds of whole years); final model refit on all of them
    test year     : last year        -> reported metrics
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import DUST_AOD_THRESHOLD, FEATURE_LABELS, FEATURES, LOCATIONS, add_features

SEED = 7


def make_models():
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
        "random_forest": RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=5,
                                                n_jobs=-1, random_state=SEED),
        "gradient_boosting": GradientBoostingClassifier(n_estimators=250, max_depth=3, learning_rate=0.05,
                                                        subsample=0.8, random_state=SEED),
    }


def best_threshold(y, p):
    grid = np.linspace(0.05, 0.9, 86)
    f1s = [f1_score(y, p >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def metrics(y, p, thr):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {
        "roc_auc": round(roc_auc_score(y, p), 4),
        "pr_auc": round(average_precision_score(y, p), 4),
        "brier": round(brier_score_loss(y, p), 4),
        "threshold": round(thr, 3),
        "precision": round(precision_score(y, yhat, zero_division=0), 4),
        "recall": round(recall_score(y, yhat, zero_division=0), 4),
        "f1": round(f1_score(y, yhat, zero_division=0), 4),
        "accuracy": round(float((yhat == y).mean()), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n": int(len(y)), "positives": int(y.sum()),
    }


def export_gb(gb, X_example):
    init = float(gb._raw_predict_init(X_example[:1])[0, 0])
    trees = []
    for est in gb.estimators_[:, 0]:
        t = est.tree_
        trees.append({
            "f": t.feature.tolist(),
            "t": [float(v) for v in t.threshold],  # full precision; compared against float32(x)
            "l": t.children_left.tolist(),
            "r": t.children_right.tolist(),
            "v": [round(float(v), 7) for v in t.value[:, 0, 0]],
        })
    return {"type": "gradient_boosting", "init": init, "lr": gb.learning_rate, "trees": trees}


def gb_predict_json(m, X):
    """Pure-python evaluator identical to the one in the web app (for verification)."""
    X = np.asarray(X, dtype=np.float32).astype(np.float64)  # trees see float32 inputs (JS: Math.fround)
    out = np.full(len(X), m["init"])
    for tr in m["trees"]:
        for i, x in enumerate(X):
            n = 0
            while tr["l"][n] != -1:
                n = tr["l"][n] if x[tr["f"][n]] <= tr["t"][n] else tr["r"][n]
            out[i] += m["lr"] * tr["v"][n]
    return 1 / (1 + np.exp(-out))


def main(csv_path, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(csv_path)
    df = add_features(raw).dropna(subset=FEATURES + ["DUST_STORM"]).reset_index(drop=True)
    df["DUST_STORM"] = df["DUST_STORM"].astype(int)
    df["YEAR"] = df["DATE"].dt.year
    df["MONTH"] = df["DATE"].dt.month
    years = sorted(df["YEAR"].unique())
    test_year, valid_year = years[-1], years[-2]
    print(f"Rows {len(df):,} | years {years[0]}-{years[-1]} | test {test_year} | threshold: out-of-fold over training years")
    print(f"Dust-storm days (AOD_55 >= {DUST_AOD_THRESHOLD}): {df.DUST_STORM.mean():.1%}")

    trainval = df[df.YEAR < test_year]
    test = df[df.YEAR == test_year]
    Xtv, ytv = trainval[FEATURES].values, trainval.DUST_STORM.values
    Xt, yt = test[FEATURES].values, test.DUST_STORM.values
    # Alert threshold from out-of-fold predictions over all training years (3 folds of whole years),
    # which is steadier than tuning on one year when dust storms are rare.
    tv_years = sorted(trainval.YEAR.unique())
    folds = [set(tv_years[k::3]) for k in range(3)]
    Xv, yv = Xtv, ytv  # used by the wind-only baseline below

    results, final_models = {}, {}
    for name in make_models():
        oof = np.zeros(len(trainval))
        for hold in folds:
            m = trainval.YEAR.isin(hold).values
            model = make_models()[name].fit(Xtv[~m], ytv[~m])
            oof[m] = model.predict_proba(Xtv[m])[:, 1]
        thr = best_threshold(ytv, oof)
        final = make_models()[name].fit(Xtv, ytv)
        pt = final.predict_proba(Xt)[:, 1]
        results[name] = metrics(yt, pt, thr)
        results[name]["oof_roc_auc"] = round(roc_auc_score(ytv, oof), 4)
        final_models[name] = final
        r = results[name]
        print(f"{name:18s} AUC {r['roc_auc']:.3f}  PR-AUC {r['pr_auc']:.3f}  "
              f"F1 {r['f1']:.3f}  P {r['precision']:.3f}  R {r['recall']:.3f}  thr {thr:.2f}  (OOF AUC {r['oof_roc_auc']:.3f})")

    # Baseline: wind only rule (max wind >= best cut) to show what the model adds
    cuts = np.arange(5, 14, 0.25)
    best_cut = max(cuts, key=lambda c: f1_score(yv, Xv[:, 0] >= c, zero_division=0))
    base = (Xt[:, 0] >= best_cut).astype(int)
    results["wind_rule"] = {
        "rule": f"WS10M_MAX >= {best_cut:.2f} m/s",
        "precision": round(precision_score(yt, base, zero_division=0), 4),
        "recall": round(recall_score(yt, base, zero_division=0), 4),
        "f1": round(f1_score(yt, base, zero_division=0), 4),
    }
    print("wind-only rule     ", results["wind_rule"])

    gb = final_models["gradient_boosting"]
    gb_json = export_gb(gb, Xt)
    check = gb_predict_json(gb_json, Xt[:400])
    err = float(np.abs(check - gb.predict_proba(Xt[:400])[:, 1]).max())
    print(f"JSON evaluator max abs error vs sklearn: {err:.2e}")
    assert err < 1e-5

    lr = final_models["logistic"]
    sc, clf = lr.named_steps["standardscaler"], lr.named_steps["logisticregression"]
    lr_json = {"type": "logistic", "mean": sc.mean_.round(6).tolist(), "scale": sc.scale_.round(6).tolist(),
               "coef": clf.coef_[0].round(6).tolist(), "intercept": float(clf.intercept_[0])}

    perm = permutation_importance(gb, Xt, yt, scoring="roc_auc", n_repeats=8, random_state=SEED)
    importance = sorted(
        [{"feature": f, "label": FEATURE_LABELS[f], "perm_auc_drop": round(float(m), 4),
          "gini": round(float(g), 4)}
         for f, m, g in zip(FEATURES, perm.importances_mean, gb.feature_importances_)],
        key=lambda d: -d["perm_auc_drop"])

    pt_gb = gb.predict_proba(Xt)[:, 1]
    fpr, tpr, _ = roc_curve(yt, pt_gb)
    idx = np.unique(np.linspace(0, len(fpr) - 1, 60).astype(int))
    roc = {"fpr": fpr[idx].round(4).tolist(), "tpr": tpr[idx].round(4).tolist()}

    # Per location x month medians -> default slider values in the app
    inputs = ["WS10M_MAX", "WS10M", "WS10M_MAX_LAG1", "WD10M", "T2M_MAX", "RH2M", "PS_CHG", "PRECIP_3D", "GWETTOP", "AOD_LAG1"]
    clim = {}
    for (loc, mo), g in df.groupby(["LOCATION", "MONTH"]):
        c = {k: round(float(g[k].median()), 3) for k in inputs}
        # circular mean for direction
        ang = np.deg2rad(g["WD10M"])
        c["WD10M"] = round(float(np.rad2deg(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360), 1)
        c["p90_WS10M_MAX"] = round(float(g["WS10M_MAX"].quantile(0.9)), 2)
        c["dust_freq"] = round(float(g["DUST_STORM"].mean()), 4)
        clim.setdefault(loc, {})[int(mo)] = c

    locs = [{"name": n, "lat": la, "lon": lo, "region": r,
             "dust_days_per_year": round(float(df[df.LOCATION == n].groupby("YEAR").DUST_STORM.sum().mean()), 1)}
            for n, la, lo, r in LOCATIONS if n in set(df.LOCATION)]

    tuning_file = Path(str(csv_path).replace(".csv", "_tuning.json"))
    tuning = json.loads(tuning_file.read_text()) if tuning_file.exists() else None
    # Which NASA MODIS dust intensity best matches this data's dust-storm days? (if fds.json is present)
    modis_match = None
    fds_file = out_dir / "fds.json"
    if fds_file.exists():
        fds = json.loads(fds_file.read_text())
        dim = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
        real = {c: float(g.groupby("YEAR").DUST_STORM.sum().mean()) for c, g in df.groupby("LOCATION")}
        best = None
        for t in fds["thresholds"]:
            errs = []
            for c, d in real.items():
                row = fds["cities"].get(c, {}).get("flag1", {}).get(t)
                if row and all(v is not None for v in row):
                    errs.append(abs(np.log((d + 0.5) / (float(np.sum(np.array(row) / 100 * dim)) + 0.5))))
            if errs and (best is None or np.mean(errs) < best[1]):
                best = (t, float(np.mean(errs)))
        if best:
            modis_match = {"threshold": best[0], "flag": 1, "mean_abs_log_ratio": round(best[1], 3)}
            print(f"Closest NASA MODIS intensity to this data's dust days: DOD > {best[0]} (flag 1)")
    model_json = {
        "sample_tuned_to": tuning,
        "modis_match": modis_match,
        "years": [int(years[0]), int(years[-1])],
        "data_source": ("Simulated weather in NASA POWER format" if "SIMULATED" in Path(csv_path).name.upper()
                        else "NASA POWER daily point data: MERRA-2 meteorology, CERES SYN1deg aerosol optical depth (AOD_55)"),
        "source_csv": Path(csv_path).name,
        "simulated": "SIMULATED" in Path(csv_path).name.upper(),
        "label_rule": f"AOD_55 >= {DUST_AOD_THRESHOLD}",
        "aod_threshold": DUST_AOD_THRESHOLD,
        "features": FEATURES, "feature_labels": FEATURE_LABELS,
        "split": {"fit": [int(years[0]), int(test_year) - 1], "valid": "out-of-fold (3 folds of whole years)", "test": int(test_year)},
        "aod_typical": round(float(df["AOD_55"].median()), 3),
        "metrics": results, "importance": importance, "roc": roc,
        "models": {"gradient_boosting": gb_json, "logistic": lr_json},
        "climatology": clim, "locations": locs,
    }
    (out_dir / "model.json").write_text(json.dumps(model_json, separators=(",", ":")))

    # Compact daily series for the explorer charts
    df["P_GB"] = gb.predict_proba(df[FEATURES].values)[:, 1]
    def clean_list(values, nd):
        return [None if (v is None or (isinstance(v, float) and np.isnan(v))) else round(float(v), nd) for v in values]

    series = {}
    for loc, g in df.groupby("LOCATION"):
        series[loc] = {
            "date": g["DATE"].dt.strftime("%Y-%m-%d").tolist(),
            "aod": clean_list(g["AOD_55"], 3),
            "wmax": clean_list(g["WS10M_MAX"], 2),
            "rh": clean_list(g["RH2M"], 1),
            "gwet": clean_list(g["GWETTOP"], 3),
            "rain": clean_list(g["PRECTOTCORR" if "PRECTOTCORR" in g else "PRECTOT"], 2),
            "p": clean_list(g["P_GB"], 3),
        }
    (out_dir / "series.json").write_text(json.dumps(series, separators=(",", ":"), allow_nan=False))
    print(f"Wrote {out_dir/'model.json'} and {out_dir/'series.json'}")
    from build_data_js import main as build_js
    build_js(out_dir)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../data/saudi_dust_sample_SIMULATED.csv",
         sys.argv[2] if len(sys.argv) > 2 else "../site/data")
