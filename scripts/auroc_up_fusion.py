#!/usr/bin/env python3
"""AI + radiologist decision support (separate from AI-only results): PI-RADS from the PI-CAI marksheet fused with
the out-of-fold AI patient scores. PI-RADS never enters the hypervector model's own inputs.

PI-RADS per exam = max of the marksheet's lesion_PIRADS list (every exam has at least one value, 1-5; values that
are not numbers are ignored). AI members (all out-of-fold patient scores, pooled over the 5 CV folds):
  best_sota   merged image + clinical score (cv_clean_hknnw merged)
  record      AUROC-track single HDC record f4_top_nn_triad (0.856)
  nnunet      AUROC-track csPCa nnU-Net detector, max probability (outer-fold validation softmax)
  triad       Triad MAE stage-3 probe (fe_runs/triad_mae_s3)
  ai_fusion   equal-weight rank mean of the four (the AUROC-track 4-way fusion)
Fusions (pre-specified):
  rank mean (best_sota, PI-RADS); rank mean (ai_fusion, PI-RADS)
  nested logistic stack: per outer fold f, L2 logistic regression on the other folds' out-of-fold member scores
  (rank-normalised within the training folds, PI-RADS as a numeric 1-5 feature), C from {0.01, 0.1, 1, 10} by
  leave-one-fold-out inside them; applied to fold f.
Paired patient-cluster bootstrap (2,000) vs best_sota, vs ai_fusion and vs PI-RADS alone.

  python scripts/auroc_up_fusion.py --out /data/auroc/up/fusion.json
"""
import argparse
import csv
import json
import os
import pickle

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

import _path  # noqa: F401
from run_auroc import auc, bootstrap, marksheet

ap = argparse.ArgumentParser()
ap.add_argument("--labels", default="/data/picai_labels/clinical_information/marksheet.csv")
ap.add_argument("--reference", default="/data/sota/base/cv_clean_hknnw_cases.pkl")
ap.add_argument("--best-sota", default="", help="alternative best_sota cases pickle (e.g. with filled PSAD)")
ap.add_argument("--out", default="/data/auroc/up/fusion.json")
a = ap.parse_args()
_, Y, _, PID = marksheet(a.labels)
rows = {int(r["study_id"]): r for r in csv.DictReader(open(a.labels))}
sp = json.load(open("/data/sota/base/splits.json"))


def pirads(r):
    v = []
    for t in (r.get("lesion_PIRADS") or "").split(","):
        try:
            v.append(int(float(t)))
        except ValueError:
            pass
    return max(v) if v else np.nan


K = pickle.load(open(a.best_sota or a.reference, "rb"))
bs = {}
for f in range(5):
    bs.update(K[("merged", f)]["case_pred"])
ids = sorted(bs)
fold = {}
for f in range(5):
    for p in sp[f"fold{f}"]["test"]:
        fold[int(p)] = f
y = np.array([Y[i] for i in ids])
pid = np.array([PID[i] for i in ids])
fo = np.array([fold[PID[i]] for i in ids])
nn = {}
for f in range(5):
    nn.update({k: v["nn_max"] for k, v in pickle.load(open(f"/data/auroc/desc/nnunet/fold{f}.pkl", "rb"))["test"].items()})
M = {"best_sota": np.array([bs[i] for i in ids]),
     "record": np.array([pickle.load(open("/data/auroc/runs/f4_top_nn_triad_pred.pkl", "rb"))[i] for i in ids]),
     "nnunet": np.array([nn[i] for i in ids]),
     "triad": np.array([pickle.load(open("/data/auroc/fe_runs/triad_mae_s3_pred.pkl", "rb"))[i] for i in ids])}
pr = np.array([pirads(rows[i]) for i in ids])
assert not np.isnan(pr).any(), "missing PI-RADS"
R = {k: rankdata(v) / len(v) for k, v in M.items()}
M["ai_fusion"] = sum(R[k] for k in ("best_sota", "record", "nnunet", "triad")) / 4
prr = rankdata(pr) / len(pr)
S = {"PI-RADS alone": pr, **M,
     "rank(best_sota, PI-RADS)": rankdata(M["best_sota"]) / len(y) + prr,
     "rank(ai_fusion, PI-RADS)": rankdata(M["ai_fusion"]) / len(y) + prr}


def stack(cols):
    """Nested logistic stack; returns out-of-fold scores."""
    out = np.zeros(len(y))
    for f in range(5):
        tr, te = fo != f, fo == f

        def feats(idx_fit, idx_apply):
            X = []
            for c in cols:
                ref = np.sort(c[idx_fit])
                X.append(np.searchsorted(ref, c[idx_apply]) / len(ref))
            return np.stack(X, 1)
        best = None
        for C in (0.01, 0.1, 1.0, 10.0):
            sc = []
            for g in sorted(set(fo[tr])):
                itr, iva = tr & (fo != g), tr & (fo == g)
                m = LogisticRegression(C=C, max_iter=2000).fit(feats(itr, itr), y[itr])
                sc.append(auc(y[iva], m.decision_function(feats(itr, iva))))
            if best is None or np.mean(sc) > best[0]:
                best = (np.mean(sc), C)
        m = LogisticRegression(C=best[1], max_iter=2000).fit(feats(tr, tr), y[tr])
        out[te] = m.decision_function(feats(tr, te))
    return out


S["stack(AI members)"] = stack([M[k] for k in ("best_sota", "record", "nnunet", "triad")])
S["stack(AI members + PI-RADS)"] = stack([M[k] for k in ("best_sota", "record", "nnunet", "triad")] + [pr.astype(float)])
res = {"n": int(len(y)), "n_pos": int(y.sum()), "pirads_missing": int(np.isnan(pr).sum()), "rows": {}}
for n, s in S.items():
    r = {"auroc": float(auc(y, s))}
    for ref in ("best_sota", "ai_fusion", "PI-RADS alone"):
        if n != ref:
            d = bootstrap(y, s, S[ref], pid)
            r[f"diff_vs_{ref}"] = [float(x) for x in d]
    res["rows"][n] = r
    print(f"{n:32s} AUROC {r['auroc']:.4f}  " + "  ".join(f"{k[8:]} {v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]"
                                                         for k, v in r.items() if k.startswith("diff")), flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1)
