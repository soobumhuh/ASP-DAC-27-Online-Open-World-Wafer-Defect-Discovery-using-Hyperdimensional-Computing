#!/usr/bin/env python3
"""Hypervector database: model-level leave-one-centre-out T7 (neighbour-label scorer), frozen settings.

Per held-out PI-CAI centre C (items from hvdb_build.py --loco):
  query     centre C's exams; candidates / record fields from best_sota's loco_<C> maps (trained on the other two
            centres); A1 content from the Dataset504 detector trained without C (hvdb_nnunet_features.py --mode loco)
  database  exams of the other two centres D; candidates from locoin_<C>_<D> maps (trained on the third centre, so
            out-of-sample, never on C); content from the same detector trained without C
  encoders  fitted on the database items only (record level edges, content mean / std, clinical level edges)
  frozen    D = 2048, projection seed as in the CV, k = 40 (the CV choice), zone-filtered vote with prior,
            clinical weight 0.25 and clinical seed 0 (as best_sota's run_loco.py); nothing tuned on C or elsewhere
Patient score: z(max candidate score) + 0.25 z(clinical record trained on loco_<C>'s training exams), z from loco_<C>'s
validation exams. Writes <out>/loco_<type>_cases.pkl (centre = fold key) for native_eval.py / bootstrap_ci.py.

  PYTHONPATH=scripts python scripts/hvdb_loco_eval.py --types record content_A1L+record
"""
import argparse
import json
import os
import pickle

import numpy as np
from sklearn.metrics import roc_auc_score

import _path  # noqa: F401
import hvdb_eval as V
from mri_hdc import hvdb as H
from mri_hdc import patient as PT
from mri_hdc import rescorer as RS
from mri_hdc.pipeline import load_config, splits

CENTRES = ["PCNN", "RUMC", "ZGT"]


def main():
    cfg = load_config(A.config)
    fields = RS.NUM + list(cfg["rescorer"].get("extra_fields", []))
    rows = PT.read_marksheet(os.path.join(cfg["paths"]["labels_dir"], "clinical_information", "marksheet.csv"))
    meta = pickle.load(open(os.path.join(A.items, "fixed.pkl"), "rb"))
    ex = meta["exams"]
    sp = splits(cfg)
    d = np.load(cfg["paths"]["slices"], mmap_mode="r")
    sid = np.asarray(d["study_id"])
    rows_of = {}
    for i in np.lexsort((np.asarray(d["slice_z"]), sid)):
        rows_of.setdefault(int(sid[i]), []).append(int(i))
    lesion = d["lesion_mask"]
    os.makedirs(A.out, exist_ok=True)
    summary = {}
    for t in A.types:
        K, per = {}, []
        for c in CENTRES:
            data = pickle.load(open(os.path.join(A.items, f"loco_{c}.pkl"), "rb"))
            F = V.Fold(c, data, meta, fields)
            assert not (F.db & (F.centre == c)).any() and (F.centre[F.role == "query"] == c).all()
            re = H.record_encoder(A.D, fields, [F.feats[i] for i in np.where(F.dbc)[0]])
            P = H.pack(H.encode_record(re, F.feats))
            if t != "record":
                X = np.load(os.path.join(A.items, f"nnunetL_fold{c}.npy"))
                ce = H.ContentEncoder(X.shape[1], A.D).fit(X[F.db])
                P = np.concatenate([H.pack(ce.encode(X)), P], 1)
            dbc = np.where(F.dbc)[0]
            yd, prior = F.tp[dbc].astype(float), float(F.tp[dbc].mean())
            sc = {}
            for role in ("query", "val"):
                qi = np.where((F.role == role) & (F.kind == "cand"))[0]
                sc[role] = (qi, V.knn_scores(V.dist_hv(P, qi, dbc), yd, F.zone[qi], F.zone[dbc], A.k, prior))
            qi, s = sc["query"]
            keep = {}
            r = V.picai_items(F, qi, s, rows_of, lesion, keep=keep, all_studies=sorted(set(F.study[F.role == "query"])))
            cases = {k: sorted(x for x in ex if ex[x]["patient"] in set(sp[f"loco_{c}"][k])) for k in ("train", "val", "test")}
            y = {k: [ex[x]["cspca"] for x in cases[k]] for k in cases}
            clin = PT.clinical_scores(rows, {}, cases, y, seed=0, fields=cfg["patient"].get("fields"))
            mx = {}
            for role in ("query", "val"):
                for i, v in zip(*sc[role]):
                    mx[(role, F.study[i])] = max(mx.get((role, F.study[i]), 0.0), v)
            img_val = [mx.get(("val", x), 0.0) for x in cases["val"]]
            img_test = [mx.get(("query", x), 0.0) for x in cases["test"]]
            merged = PT.merge(img_val, img_test, clin["val"], clin["test"], A.w)
            K[("merged", c)] = {**keep, "case_pred": dict(zip(cases["test"], map(float, merged)))}
            cands = {x: ((len(rows_of[x]), 96, 96), []) for x in sorted(set(F.study[F.role == "query"]))}
            for i, v in zip(qi, s):
                cands[F.study[i]][1].append((F.items[i]["mask"], float(v)))
            K[("candidates", c)] = cands
            per.append({"centre": c, "crop_lesion_ap": r["lesion_ap"], "crop_auroc": float(roc_auc_score(y["test"], merged)),
                        "n_exams": len(cases["test"]), "n_db_cands": int(len(dbc))})
            print(t, per[-1], flush=True)
        pickle.dump(K, open(os.path.join(A.out, f"loco_{t}_cases.pkl"), "wb"))
        summary[t] = per
    json.dump(summary, open(os.path.join(A.out, "loco_crop.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sota/best_sota.yaml")
    ap.add_argument("--items", default="/data/hvdb/items")
    ap.add_argument("--out", default="/data/hvdb/loco")
    ap.add_argument("--types", nargs="+", default=["record"])
    ap.add_argument("--D", type=int, default=2048)
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--w", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=16)
    A = ap.parse_args()
    V.ARGS = A
    main()
