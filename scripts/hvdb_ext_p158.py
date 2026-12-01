#!/usr/bin/env python3
"""Hypervector database: external image-only test on Prostate158 (frozen; nothing tuned on Prostate158).

Stages
  items     best_sota's frozen final model on the Prostate158 slices (as scripts/apply_final.py): maps, extraction ->
            candidates with their record fields (the same candidates best_sota was scored with), plus each exam's
            crop box / kept slices on its native T2W grid (from our segmenter's gland, as apply_final.native_case)
  features  (nnU-Net env, CPU or GPU) the five PI-CAI fold detectors of Dataset503 (never trained on Prostate158) on
            each exam, nnU-Net-preprocessed from nnunet_in (T2W / ADC / high-b); decoder stage 3 pooled inside every
            candidate as for the PI-CAI A1 items
  score     per fold detector f: database = every PI-CAI candidate of outer fold f's item set (query + database
            roles = all 1,500 exams), A1 content from detector f + record; the record / content encoders are fitted on
            that database; each Prostate158 candidate scored by the zone-filtered 40-NN vote with prior (the CV
            setting); the five scores averaged. Record-only scored the same way as a reference. Patient score =
            max candidate score (image only; Prostate158 has no PSA), as best_sota. Native-grid picai_eval against
            reader 1, bootstrap CIs and paired differences vs best_sota (eval_best_sota/cases.pkl), same draws.

  python scripts/hvdb_ext_p158.py items
  /data/sota/envs/nnunet/bin/python scripts/hvdb_ext_p158.py features --device cpu
  PYTHONPATH=scripts python scripts/hvdb_ext_p158.py score
"""
import argparse
import json
import os
import pickle
import sys
import time
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
P158 = "/data/sota/external/prostate158"
OUT = "/data/hvdb/p158"
G = {}


def sid2key(s):
    return f"p158_{int(s) - 9000000:03d}"


def _box(key):
    import SimpleITK as sitk
    from mri_hdc import data as D
    t2 = sitk.ReadImage(os.path.join(P158, "nnunet_in", key + "_0000.nii.gz"), sitk.sitkFloat32)
    gl = D.read_anatomy("", key, t2, seg_dir=os.path.join(P158, "seg"))[0]
    y0, y1, x0, x1 = D.square_box(gl, 0.25, gl.shape)
    area = (y1 - y0) * (x1 - x0)
    kept = [z for z in range(gl.shape[0]) if gl[z, y0:y1, x0:x1].sum() >= 0.02 * area]
    return key, {"shape": gl.shape, "box": (y0, y1, x0, x1), "kept": kept}


def items(a):
    import apply_final as AF
    from mri_hdc import data as D, extraction as X, maps as M
    from mri_hdc.pipeline import ensemble_maps, load_config
    cfg = load_config(a.config)
    sl = os.path.join(P158, "slices.npz")
    d = D.load_slices(sl)
    d["adc_raw"] = np.load(sl.replace(".npz", "_adc_raw.npy"), mmap_mode="r")
    cfg["_ext_resnet"] = sl.replace(".npz", "_resnet_l2.npy")
    cfg["_ext_features"] = ""
    test = AF.member_maps(cfg, d, len(d["study_id"]))
    ref = ensemble_maps(cfg, "final")["val"]
    ext = X.extract(test, ref, cfg["extraction"], d, cfg["run"]["workers"])
    ref_c = pickle.load(open(os.path.join(P158, "eval_best_sota", "cases.pkl"), "rb"))["candidates"]
    ref_m = {k: sorted(tuple(m[:5]) for m, _ in c) for k, _, c in ref_c}
    same = all(sorted(tuple(c["mask"][:5]) for c in ext[s][0]) == ref_m[sid2key(s)] for s in ext)
    with get_context("fork").Pool(12) as p:
        boxes = dict(p.map(_box, [sid2key(s) for s in ext]))
    for s, (cands, shape) in ext.items():
        assert len(boxes[sid2key(s)]["kept"]) == shape[0], s
    os.makedirs(OUT, exist_ok=True)
    pickle.dump({"ext": {s: ([{k: c[k] for k in ("conf", "feats", "mask")} for c in cands], shape)
                         for s, (cands, shape) in ext.items()}, "boxes": boxes, "same_as_best_sota": bool(same)},
                open(os.path.join(OUT, "items.pkl"), "wb"))
    print("candidates", sum(len(c) for c, _ in ext.values()), "same as best_sota:", same)


def features(a):
    import torch
    import hvdb_nnunet_features as NF
    import nnunetv2.inference.predict_from_raw_data as PR
    from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
    from nnunetv2.training.nnUNetTrainer.variants.loss.nnUNetTrainerCELoss import nnUNetTrainerCELoss
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    torch.set_num_threads(a.threads)
    _f = PR.recursive_find_trainer_class_by_name
    PR.recursive_find_trainer_class_by_name = lambda n, *x: nnUNetTrainerCELoss if n == "nnUNetTrainerCELoss_250epochs" else _f(n, *x)
    plans = json.load(open(os.path.join(NF.PRE, "nnUNetPlans.json")))
    pm = PlansManager(plans)
    cm = pm.get_configuration("3d_fullres")
    dj = json.load(open(os.path.join(NF.PRE, "dataset.json")))
    c3 = plans["configurations"]["3d_fullres"]
    patch, strides = c3["patch_size"], c3["architecture"]["arch_kwargs"]["strides"]
    stride = tuple(int(np.prod([s[ax] for s in strides[:3]])) for ax in range(3))
    C = c3["architecture"]["arch_kwargs"]["features_per_stage"][2]
    it = pickle.load(open(os.path.join(OUT, "items.pkl"), "rb"))
    keys = sorted(it["ext"])
    if a.limit:
        keys = keys[:a.limit]
    pre = DefaultPreprocessor(verbose=False)
    dev = torch.device(a.device)
    nets = []
    for f in range(5):
        p = PR.nnUNetPredictor(use_mirroring=False, device=dev, verbose=False)
        p.initialize_from_trained_model_folder(NF.RES, use_folds=(f,), checkpoint_name="checkpoint_final.pth")
        nets.append(p.network.to(dev).eval())
    op = os.path.join(OUT, "a1_features.pkl")
    out = pickle.load(open(op, "rb")) if os.path.exists(op) else {}
    for s in keys:
        if s in out:
            continue
        t0 = time.time()
        k = sid2key(s)
        files = [os.path.join(P158, "nnunet_in", f"{k}_000{c}.nii.gz") for c in range(3)]
        x, _, props = pre.run_case(files, None, pm, cm, dj)
        props["shape_after_resampling"] = x.shape[1:]
        cands, shape = it["ext"][s]
        vec = []
        for net in nets:
            F = NF.features(net, x.astype(np.float32), patch, stride, C, torch, device=a.device)
            vec.append([NF.pool(F, *NF.region_cells(c["mask"], it["boxes"][k], props, stride, F.shape[1:])) for c in cands])
        out[s] = np.array(vec, np.float32)  # (5 detectors, n candidates, 256)
        pickle.dump(out, open(op + ".tmp", "wb"))
        os.replace(op + ".tmp", op)
        print(f"{k}: {len(cands)} cands, {time.time() - t0:.1f}s", flush=True)


def score(a):
    import hvdb_eval as V
    import apply_final as AF
    from mri_hdc import hvdb as H, rescorer as RS
    from mri_hdc.pipeline import load_config
    cfg = load_config(a.config)
    fields = RS.NUM + list(cfg["rescorer"].get("extra_fields", []))
    it = pickle.load(open(os.path.join(OUT, "items.pkl"), "rb"))
    A1 = pickle.load(open(os.path.join(OUT, "a1_features.pkl"), "rb"))
    studies = sorted(it["ext"])
    assert all(s in A1 for s in studies), "features incomplete"
    q = [(s, j) for s in studies for j in range(len(it["ext"][s][0]))]
    qfeats = [it["ext"][s][0][j]["feats"] for s, j in q]
    qzone = np.array([x["zone"] for x in qfeats])
    meta = pickle.load(open(os.path.join(a.items, "fixed.pkl"), "rb"))
    scores = {t: [] for t in ("record", "content_A1+record")}
    for f in range(5):
        data = pickle.load(open(os.path.join(a.items, f"fold{f}.pkl"), "rb"))
        F = V.Fold(f, data, meta, fields)
        X = np.load(os.path.join(a.items, f"nnunet1_fold{f}.npy"))
        db = np.where(np.isin(F.role, ["db", "query"]) & (F.kind == "cand"))[0]
        re = H.record_encoder(2048, fields, [F.feats[i] for i in db])
        ce = H.ContentEncoder(X.shape[1], 2048).fit(X[np.isin(F.role, ["db", "query"])])
        Rdb, Rq = H.pack(H.encode_record(re, [F.feats[i] for i in db])), H.pack(H.encode_record(re, qfeats))
        Xq = np.concatenate([np.asarray(A1[s][f]).reshape(-1, X.shape[1]) for s in studies])
        Cdb, Cq = H.pack(ce.encode(X[db])), H.pack(ce.encode(Xq))
        yd, zd = F.tp[db].astype(float), F.zone[db]
        prior = float(yd.mean())
        for t, (Pq, Pd) in {"record": (Rq, Rdb), "content_A1+record": (np.concatenate([Cq, Rq], 1),
                                                                        np.concatenate([Cdb, Rdb], 1))}.items():
            dist = H.HammingIndex(Pd).dist(Pq).astype(float)
            scores[t].append(V.knn_scores(dist, yd, qzone, zd, a.k, prior))
        print(f"fold {f}: database {len(db)} candidates", flush=True)
    G_res, out = {}, {}
    AF.G.update(t2={sid2key(s): os.path.join(P158, "nnunet_in", sid2key(s) + "_0000.nii.gz") for s in studies},
                seg=os.path.join(P158, "seg"), labels=os.path.join(P158, "labels"))
    ref = pickle.load(open(os.path.join(P158, "eval_best_sota", "cases.pkl"), "rb"))
    for t, sc in scores.items():
        s_mean = np.mean(sc, 0)
        per = {}
        for (s, j), v in zip(q, s_mean):
            per.setdefault(s, []).append(float(v))
        items_ = [(sid2key(s), it["ext"][s][1], [(c["mask"], v) for c, v in zip(it["ext"][s][0], per.get(s, []))])
                  for s in studies]
        with get_context("fork").Pool(12) as p:
            res = dict(p.map(AF.native_case, items_, chunksize=2))
        cp = {sid2key(s): max(per.get(s, []), default=0.0) for s in studies}
        G_res[t] = (res, cp)
    ks = sorted(k for k in G_res["record"][0] if "reader1" in G_res["record"][0][k])
    runs = {"best_sota": ({k: ref["native"][k]["reader1"][0] for k in ks}, {k: ref["native"][k]["reader1"][1] for k in ks},
                          {k: ref["case_pred"][k] for k in ks})}
    for t, (res, cp) in G_res.items():
        runs[t] = ({k: res[k]["reader1"][0] for k in ks}, {k: res[k]["reader1"][1] for k in ks}, {k: cp[k] for k in ks})
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, len(ks), len(ks)) for _ in range(a.n)]
    names = ["patient_auroc", "lesion_ap", "picai_score", "froc_sens_at_0.5fp", "froc_sens_at_1fp"]
    pt = {n: AF.metrics(*r) for n, r in runs.items()}
    bt = {n: np.array([AF.metrics(*r, dr) for dr in draws]) for n, r in runs.items()}
    for n in runs:
        out[n] = {m: {"value": float(pt[n][i]), "ci95": np.nanpercentile(bt[n][:, i], [2.5, 97.5]).tolist(),
                      "diff_vs_best_sota": float(pt[n][i] - pt["best_sota"][i]),
                      "diff_ci95": np.nanpercentile(bt[n][:, i] - bt["best_sota"][:, i], [2.5, 97.5]).tolist(),
                      "p_better": float(np.nanmean(bt[n][:, i] > bt["best_sota"][:, i]))} for i, m in enumerate(names)}
        print(n, {m: (round(v["value"], 3), round(v["diff_vs_best_sota"], 3), [round(x, 3) for x in v["diff_ci95"]])
                  for m, v in out[n].items() if m in names[:3]}, flush=True)
    json.dump({"n": len(ks), "n_pos": int(sum(runs["best_sota"][1].values())), "k": a.k, "runs": out},
              open(os.path.join(OUT, "result.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["items", "features", "score"])
    ap.add_argument("--config", default="configs/sota/best_sota.yaml")
    ap.add_argument("--items", default="/data/hvdb/items")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    {"items": items, "features": features, "score": score}[a.stage](a)
