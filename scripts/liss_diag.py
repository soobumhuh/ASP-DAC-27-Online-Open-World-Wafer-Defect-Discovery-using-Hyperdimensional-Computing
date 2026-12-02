#!/usr/bin/env python3
"""Label-free diagnostics of the frozen best_sota model on an external slice set: per-exam z-map statistics
against the final model's PI-CAI validation maps (the extraction calibration), so domain shift and missed exams
can be seen without looking at any label. Maps are cached (<out>/maps.pkl) for re-use."""
import argparse
import os
import pickle

import numpy as np

import _path  # noqa: F401
from apply_final import member_maps
from mri_hdc import data as D, extraction as X
from mri_hdc.pipeline import ensemble_maps, load_config

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/sota/best_sota.yaml")
ap.add_argument("--slices", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
cfg = load_config(a.config)
mp = os.path.join(a.out, "maps.pkl")
if os.path.exists(mp):
    test = pickle.load(open(mp, "rb"))
else:
    d = D.load_slices(a.slices)
    cfg["_ext_resnet"] = a.slices.replace(".npz", "_resnet_l2.npy")
    cfg["_ext_features"] = ""
    test = member_maps(cfg, d, len(d["study_id"]))
    pickle.dump(test, open(mp, "wb"))
ref = ensemble_maps(cfg, "final")["val"]
off, temp, _ = X.calibration(ref, cfg["extraction"])


def stats(c):
    m = c["map"].astype(np.float32)
    v = m[~np.isnan(m)]
    return {"p50": float(np.median(v)), "p99": float(np.percentile(v, 99)), "max": float(v.max()),
            "frac_above_off": float((v > off).mean()), "pmax": float(1 / (1 + np.exp(-(v.max() - off) / temp)))}


def summ(rows, tag):
    k = ["p50", "p99", "max", "frac_above_off", "pmax"]
    arr = np.array([[r[x] for x in k] for r in rows])
    print(f"{tag:22s} n={len(rows):4d} " + " ".join(f"{x}={np.median(arr[:, i]):.3f}" for i, x in enumerate(k)))


print(f"calibration offset={off:.3f} temp={temp:.3f}")
summ([stats(c) for c in ref.values() if c["cspca"] == 0], "PI-CAI val negative")
summ([stats(c) for c in ref.values() if c["cspca"] == 1], "PI-CAI val positive")
rows = {k: stats(c) for k, c in test.items()}
summ(list(rows.values()), "external")
with open(os.path.join(a.out, "map_stats.csv"), "w") as f:
    f.write("study_id,p50,p99,max,frac_above_off,pmax\n")
    for k, r in sorted(rows.items()):
        f.write(f"{k},{r['p50']:.4f},{r['p99']:.4f},{r['max']:.4f},{r['frac_above_off']:.5f},{r['pmax']:.4f}\n")
