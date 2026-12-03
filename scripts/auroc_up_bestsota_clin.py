#!/usr/bin/env python3
"""best_sota patient score re-merged with a given marksheet (e.g. PSA density filled in). Everything else as the
nested CV run cv_clean_hknnw: image score = its out-of-fold image_only case scores, validation image scores from the
fold model's validation maps, clinical record (best_sota fields) trained on the fold's training exams with seed f,
merge weight fixed at 0.25 (the value nested CV chose in every fold). Writes a cases pickle with ('merged', f)."""
import argparse
import os
import pickle
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mri_hdc import data as D, extraction as X, patient as PT  # noqa: E402
from mri_hdc.clean import _cases  # noqa: E402
from mri_hdc.pipeline import ensemble_maps, load_config, splits  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--marksheet", required=True)
ap.add_argument("--cases", default="/data/sota/base/cv_clean_hknnw_cases.pkl")
ap.add_argument("--out", required=True)
a = ap.parse_args()
cfg = load_config("configs/sota/best_sota.yaml")
cfg["paths"]["out"] = "/data/sota/base"
K = pickle.load(open(a.cases, "rb"))
sp = splits(cfg)
d = np.load(cfg["paths"]["slices"], mmap_mode="r")
study_pid = {int(s): int(p) for s, p in zip(d["study_id"], d["patient_id"])}
study_y = {int(s): int(c) for s, c in zip(d["study_id"], d["case_cspca"])}
rows = PT.read_marksheet(a.marksheet)
scan = D.scanner_info(cfg["paths"]["images_dir"])
out, ys, ss = {}, [], []
for f in range(5):
    cases, y = _cases(sp, study_pid, study_y, f"fold{f}")
    clin = PT.clinical_scores(rows, scan, cases, y, seed=f, fields=cfg["patient"].get("fields"))
    mp = ensemble_maps(cfg, f"fold{f}")
    ev = X.extract(mp["val"], mp["val"], cfg["extraction"], None, cfg["run"]["workers"])
    img_val = [max([c["conf"] for c in ev[k][0]], default=0.0) for k in cases["val"]]
    io = K[("image_only", f)]["case_pred"]
    img_test = [io[k] for k in cases["test"]]
    merged = PT.merge(img_val, img_test, clin["val"], clin["test"], 0.25)
    out[("merged", f)] = {"case_pred": dict(zip(cases["test"], map(float, merged))), "case_target": dict(zip(cases["test"], y["test"]))}
    ys += y["test"]
    ss += list(merged)
    print(f"fold {f}: AUROC {roc_auc_score(y['test'], merged):.4f}", flush=True)
pickle.dump(out, open(a.out, "wb"))
print(f"pooled AUROC {roc_auc_score(ys, ss):.4f}")
