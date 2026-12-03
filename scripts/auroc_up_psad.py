#!/usr/bin/env python3
"""PSA density fill-in: prostate volume from our own out-of-fold gland segmenter (/data/sota/seg/oof, label > 0,
voxel volume from the image spacing), agreement with the marksheet volume, and a filled marksheet copy:
psad = marksheet psad, else psa / marksheet volume, else psa / our volume. Writes /data/auroc/up/marksheet_psadfill.csv
and /data/auroc/up/volumes.json."""
import csv
import glob
import json
import os
from multiprocessing import Pool

import numpy as np
import SimpleITK as sitk
from scipy.stats import spearmanr

SRC = "/data/picai_labels/clinical_information/marksheet.csv"


def vol(p):
    im = sitk.ReadImage(p)
    return int(os.path.basename(p).split("_")[1].split(".")[0]), float((sitk.GetArrayFromImage(im) > 0).sum() * np.prod(im.GetSpacing()) / 1000)


with Pool(32) as pool:
    V = dict(pool.map(vol, sorted(glob.glob("/data/sota/seg/oof/*.nii.gz"))))
rows = list(csv.DictReader(open(SRC)))
f = lambda s: float(s) if (s or "").strip() else np.nan
mv = np.array([f(r["prostate_volume"]) for r in rows])
ov = np.array([V[int(r["study_id"])] for r in rows])
ok = ~np.isnan(mv)
agree = {"n": int(ok.sum()), "spearman": float(spearmanr(mv[ok], ov[ok]).correlation),
         "median_ratio_ours_over_marksheet": float(np.median(ov[ok] / mv[ok])),
         "iqr_ratio": np.percentile(ov[ok] / mv[ok], [25, 75]).tolist()}
cov = {"psad_before": 0, "psad_after": 0, "from_marksheet_volume": 0, "from_our_volume": 0}
for r in rows:
    psa, psad, v = f(r["psa"]), f(r["psad"]), f(r["prostate_volume"])
    if not np.isnan(psad):
        cov["psad_before"] += 1
    elif psa > 0 and v > 0:
        r["psad"] = f"{psa / v:.4f}"
        cov["from_marksheet_volume"] += 1
    elif psa > 0:
        r["psad"] = f"{psa / V[int(r['study_id'])]:.4f}"
        cov["from_our_volume"] += 1
    if (r["psad"] or "").strip():
        cov["psad_after"] += 1
os.makedirs("/data/auroc/up/clin", exist_ok=True)
w = csv.DictWriter(open("/data/auroc/up/clin/marksheet.csv", "w", newline=""), list(rows[0]))
w.writeheader()
w.writerows(rows)
json.dump({"agreement": agree, "coverage": cov}, open("/data/auroc/up/volumes.json", "w"), indent=1)
print(json.dumps({"agreement": agree, "coverage": cov}))
