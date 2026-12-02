#!/usr/bin/env python3
"""Persistent hypervector database (store v1), step 1: one feature-extraction job per exam (main env, CPU).

A job lists everything the frozen front end must pool for one exam, on the 96 x 96 crop grid of the slice file:
  regions  best_sota candidates (PI-CAI: the out-of-fold candidates of the exam's own fold, i.e. the query items of
           hvdb_build fold<g>; external sets: the frozen final model's candidates) and ground-truth lesions (PI-CAI),
           each with its record fields and payload
  gland    the exam's gland mask
  patches  a fixed grid independent of any detection: 12 x 12 px cells on every kept slice whose gland fraction is
           >= 0.5 (location kept: slice index, slice z, cell row / column), with zone / lesion fractions as payload
  geometry crop box + kept slices on the native T2W grid and the nnU-Net input (preprocessed .b2nd for PI-CAI, raw
           nnunet_in NIfTI for external sets)
Writes <out>/jobs_<source>.pkl.

  python scripts/hvdb_store_plan.py picai
  python scripts/hvdb_store_plan.py p158
  python scripts/hvdb_store_plan.py liss
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = "/data/hvdb/store"
CELL = 12


def patch_grid(gl, zone, les):
    """(Z, 96, 96) masks -> list of (j, r, c, gland_frac, pz_frac, tz_frac, lesion_frac, flat pixel indices)."""
    out = []
    Z, S, _ = gl.shape
    for j in range(Z):
        for r in range(S // CELL):
            for c in range(S // CELL):
                sl = (j, slice(r * CELL, (r + 1) * CELL), slice(c * CELL, (c + 1) * CELL))
                g = gl[sl]
                if g.mean() < 0.5:
                    continue
                yy, xx = np.mgrid[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL]
                idx = np.ravel_multi_index((np.full(yy.size, j), yy.ravel(), xx.ravel()), gl.shape)
                out.append((j, r, c, float(g.mean()), float((zone[sl] == 1).mean()), float((zone[sl] == 2).mean()),
                            float(les[sl].mean()) if les is not None else 0.0, idx))
    return out


def rows_by_study(d):
    idx = {}
    for i in np.lexsort((np.asarray(d["slice_z"]), np.asarray(d["study_id"]))):
        idx.setdefault(int(d["study_id"][i]), []).append(int(i))
    return {k: np.array(v) for k, v in idx.items()}


def picai(a):
    z = np.load("/data/picai_all_masks.npz")
    d = {k: z[k] for k in ("study_id", "slice_z", "gland_mask", "zone_mask", "lesion_mask")}
    rows = rows_by_study(d)
    meta = pickle.load(open("/data/hvdb/items/fixed.pkl", "rb"))
    ex = meta["exams"]
    boxes = pickle.load(open("/data/hvdb/boxes.pkl", "rb"))
    jobs = {}
    for g in range(5):
        items = pickle.load(open(f"/data/hvdb/items/fold{g}.pkl", "rb"))["items"]
        for it in items:
            if it["role"] != "query" or it["kind"] not in ("cand", "gt"):
                continue
            jobs.setdefault(it["study"], []).append({"kind": it["kind"], "mask": it["mask"], "feats": it["feats"],
                                                     "conf": float(it["conf"]), "zone": int(it["zone"]),
                                                     "size": int(it["size"]), "isup": int(it["isup"]),
                                                     "tp": bool(it["tp"]), "maps": f"fold{g}"})
    out = []
    for s, r in rows.items():
        e = ex[s]
        key = f"{e['patient']}_{s}"
        gl = np.asarray(d["gland_mask"][r]) > 0
        zone = np.asarray(d["zone_mask"][r])
        les = np.asarray(d["lesion_mask"][r]) > 0
        out.append({"source": "picai", "exam": key, "study": s, "shape": gl.shape, "box": boxes[key],
                    "input": {"b2nd": f"/data/auroc/nnunet/preprocessed/Dataset503_PicaiLesionsNested/nnUNetPlans_3d_fullres/{key}"},
                    "regions": jobs.get(s, []), "gland": np.flatnonzero(gl), "patches": patch_grid(gl, zone, les),
                    "slice_z": np.asarray(d["slice_z"][r]).tolist()})
    return out


def external(a, src):
    from mri_hdc import data as D
    if src == "p158":
        root = "/data/sota/external/prostate158"
        slices, nn_in, seg = f"{root}/slices.npz", f"{root}/nnunet_in", f"{root}/seg"
        it = pickle.load(open("/data/hvdb/p158/items.pkl", "rb"))
        ext, key_of = it["ext"], (lambda s: f"p158_{int(s) - 9000000:03d}")
    else:
        root = "/data/liss_work/r2"
        slices, nn_in, seg = f"{root}/slices.npz", f"{root}/nnunet_in", f"{root}/seg"
        ext = pickle.load(open("/data/hvdb/liss/items.pkl", "rb"))["ext"]
        km = json.load(open("/data/liss_work/r3/keymap_meanfr.json"))
        sk = {v["study_id"]: k for k, v in km.items()}
        key_of = lambda s: sk[s]
    z = np.load(slices)
    d = {k: z[k] for k in ("study_id", "slice_z", "gland_mask", "zone_mask")}
    rows = rows_by_study(d)
    out = []
    import SimpleITK as sitk
    for s, (cands, shape) in sorted(ext.items()):
        key = key_of(s)
        r = rows[s]
        gl = np.asarray(d["gland_mask"][r]) > 0
        zone = np.asarray(d["zone_mask"][r])
        t2 = sitk.ReadImage(f"{nn_in}/{key}_0000.nii.gz", sitk.sitkFloat32)
        g3 = D.read_anatomy("", key, t2, seg_dir=seg)[0]
        y0, y1, x0, x1 = D.square_box(g3, 0.25, g3.shape)
        area = (y1 - y0) * (x1 - x0)
        kept = [z for z in range(g3.shape[0]) if g3[z, y0:y1, x0:x1].sum() >= 0.02 * area]
        assert len(kept) == shape[0], key
        regions = [{"kind": "cand", "mask": c["mask"], "feats": c["feats"], "conf": float(c["conf"]),
                    "zone": int(c["feats"]["zone"]), "size": int(len(c["mask"])), "isup": -1, "tp": None,
                    "maps": "final"} for c in cands]
        out.append({"source": src, "exam": key, "study": int(s), "shape": tuple(shape),
                    "box": {"shape": g3.shape, "box": (y0, y1, x0, x1), "kept": kept},
                    "input": {"nii": [f"{nn_in}/{key}_000{c}.nii.gz" for c in range(3)]},
                    "regions": regions, "gland": np.flatnonzero(gl), "patches": patch_grid(gl, zone, None),
                    "slice_z": np.asarray(d["slice_z"][r]).tolist()})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["picai", "p158", "liss"])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    jobs = picai(a) if a.source == "picai" else external(a, a.source)
    pickle.dump(jobs, open(f"{OUT}/jobs_{a.source}.pkl", "wb"), protocol=4)
    print(a.source, len(jobs), "exams,", sum(len(j["regions"]) for j in jobs), "regions,",
          sum(len(j["patches"]) for j in jobs), "patches")
