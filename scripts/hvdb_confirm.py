#!/usr/bin/env python3
"""Hypervector database: confirmation of the content_A1+record retrieval scorer before promoting it (CPU only).

Uses the cached A1 features (nnU-Net detector fold<f> for every item of outer fold f, hvdb_nnunet_features.py
--mode outer). For each configuration it writes a cases pickle for native_eval.py (stage 'merged' with the fixed
clinical weight 0.25 and stage 'merged_tuned' with the weight chosen inside the nested CV) and a JSON of the
retrieval metrics.
  seeds      random-projection seed of the content encoder (record encoder unchanged): 5 seeds at D = 2048,
             3 at D = 4096, for content_A1+record and content_A1_pc+record; plus a seed ensemble (mean of the
             per-seed neighbour scores of every candidate, the same k per seed as chosen by LOFO)
  metrics    T1 mAP (GT-lesion queries), T3 patient kNN-vote AUROC (1 region), T7 candidate scores
  tuned w    clinical merge weight chosen per outer fold by leave-one-database-fold-out over the four database folds
             (image score of a held-out database fold = max neighbour score of its candidates against the other
             database folds; clinical record trained on that nested split's training exams; both z-scored within the
             held-out fold, no labels), grid {0, 0.1, 0.25, 0.5, 1, 2}, max mean AUROC
  LOCO       T7 with the database restricted to exams of other centres than the query (leave-one-centre-out at the
             database level; the nnU-Net detector / maps are still the CV ones: a model-level LOCO would need detectors
             retrained without each centre on GPU); record-only scored the same way as the reference

  PYTHONPATH=scripts python scripts/hvdb_confirm.py --out /data/hvdb/confirm
"""
import argparse
import json
import os
import pickle
import time

import numpy as np
from sklearn.metrics import roc_auc_score

import _path  # noqa: F401
import hvdb_eval as V
import hvdb_eval2 as V2
from mri_hdc import hvdb as H
from mri_hdc import patient as PT
from mri_hdc import rescorer as RS
from mri_hdc.pipeline import load_config, splits

W_GRID = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)


def encode(F, X, D, seed):
    """P['record'], P['A1+record'], P['A1_pc+record'] (+ bits / encoders for the patient items)."""
    re = H.record_encoder(D, F.fields, [F.feats[i] for i in np.where(F.dbc)[0]])
    e = V2.CentreEncoder(X.shape[1], D, seed=seed).fit(X[F.db], F.centre[F.db])
    bits = {"record": H.encode_record(re, F.feats), "content_A1": e.encode(X),
            "content_A1_pc": e.encode_c(X, F.centre)}
    P = {k: H.pack(v) for k, v in bits.items()}
    for k in ("content_A1", "content_A1_pc"):
        P[k + "+record"] = np.concatenate([P[k], P["record"]], 1)
    F.bits, F.P, F.enc = bits, P, {"A1": e}
    return F


def t7_scores(F, P, ex, rows_of, lesion, loco=False, k_fixed=None):
    """Neighbour-label scores of the query / val candidates (+ held-out database fold image scores for tuning w)."""
    dbc = np.where(F.dbc)[0]
    efd = np.array([ex[s]["efold"] for s in F.study[dbc]])
    sc, inner = {k: [] for k in A.t7_k}, {k: {} for k in A.t7_k}
    for g in np.unique(efd):
        qg, rest = dbc[efd == g], dbc[efd != g]
        dist = V.dist_hv(P, qg, rest)
        if loco:
            dist[F.centre[qg][:, None] == F.centre[rest][None, :]] = np.inf
        for k in ([k_fixed] if k_fixed else A.t7_k):
            s = V.knn_scores(dist, F.tp[rest].astype(float), F.zone[qg], F.zone[rest], k, float(F.tp[rest].mean()))
            if not k_fixed:
                sc[k].append(V.picai_items(F, qg, s, rows_of, lesion)["picai_score"])
            for i, v in zip(qg, s):
                inner[k].setdefault(F.study[i], []).append(v)
    k = k_fixed or max(A.t7_k, key=lambda x: (np.mean(sc[x]), -x))
    out = {}
    yd, prior = F.tp[dbc].astype(float), float(F.tp[dbc].mean())
    for role in ("query", "val"):
        qi = np.where((F.role == role) & (F.kind == "cand"))[0]
        dist = V.dist_hv(P, qi, dbc)
        if loco:
            dist[F.centre[qi][:, None] == F.centre[dbc][None, :]] = np.inf
        out[role] = (qi, V.knn_scores(dist, yd, F.zone[qi], F.zone[dbc], k, prior))
    return out, k, {s: max(v) for s, v in inner[k].items()}


def tune_w(F, f, inner_img, sp, ex, rows, fields):
    """Clinical merge weight by leave-one-database-fold-out (see module docstring)."""
    z = lambda x: (np.asarray(x, float) - np.mean(x)) / (np.std(x) + 1e-9)
    aucs = {w: [] for w in W_GRID}
    for g in range(5):
        if g == f:
            continue
        nm = f"nest{f}{g}"
        cases = {c: sorted(x for x in ex if ex[x]["patient"] in set(sp[nm][c])) for c in ("train", "val", "test")}
        y = {c: [ex[x]["cspca"] for x in cases[c]] for c in cases}
        cl = PT.clinical_scores(rows, {}, cases, y, seed=10 * f + g, fields=fields)
        img = [inner_img.get(x, 0.0) for x in cases["test"]]
        for w in W_GRID:
            aucs[w].append(roc_auc_score(y["test"], z(img) + w * z(cl["test"])))
    return max(W_GRID, key=lambda w: (np.mean(aucs[w]), -w)), {str(w): float(np.mean(v)) for w, v in aucs.items()}


def main():
    t0 = time.time()
    cfg = load_config(A.config)
    fields = RS.NUM + list(cfg["rescorer"].get("extra_fields", []))
    pf = cfg["patient"].get("fields")
    rows = PT.read_marksheet(os.path.join(cfg["paths"]["labels_dir"], "clinical_information", "marksheet.csv"))
    meta, data = V.load(A.items)
    ex = meta["exams"]
    sp = splits(cfg)
    folds = {f: V.Fold(f, data[f], meta, fields) for f in range(5)}
    feat = {f: np.load(os.path.join(A.items, f"nnunet1_fold{f}.npy")) for f in range(5)}
    gl_all = pickle.load(open(os.path.join(A.items, "nnunet1_gland.pkl"), "rb"))
    d = np.load(cfg["paths"]["slices"], mmap_mode="r")
    sid = np.asarray(d["study_id"])
    rows_of = {}
    for i in np.lexsort((np.asarray(d["slice_z"]), sid)):
        rows_of.setdefault(int(sid[i]), []).append(int(i))
    lesion = d["lesion_mask"]
    os.makedirs(A.out, exist_ok=True)
    clin_cache = {}
    res = {}
    rp = os.path.join(A.out, "confirm.json")
    if os.path.exists(rp):
        res = json.load(open(rp))
    configs = [(D, s) for D, n in ((2048, A.seeds2048), (4096, A.seeds4096)) for s in range(n)]
    store = {}
    for D, seed in configs:
        for t in ("content_A1+record", "content_A1_pc+record"):
            name = f"{t}|D{D}|s{seed}"
            sfile = os.path.join(A.out, f"scores_{t}_D{D}_s{seed}.pkl")
            if name in res and os.path.exists(sfile):
                store[(t, D, seed)] = pickle.load(open(sfile, "rb"))
                continue
            rec = {}
            per = {}
            for f, F in folds.items():
                encode(F, feat[f], D, H.RP_SEED + 1000 * seed)
                # T1 mAP
                qi = np.where((F.role == "query") & (F.kind == "gt"))[0]
                di = np.where(F.db & np.isin(F.kind, ["gt", "cand"]))[0]
                r1 = V.t1(F, V.dist_hv(F.P[t], qi, di), qi, di)
                rec.setdefault("ap", []).append(r1["ap"])
                rec.setdefault("pid1", []).append(F.patient[qi])
                # T3 patients, 1 region
                src = {"A1": (feat[f], gl_all[f])}
                pit = V2.patient_items(F, src, meta, rows, pf, D, 1, H.Roles(D), clin_cache,
                                       [t.replace("+record", ""), "record", t])
                qst, qh = pit["query"]
                dst, dh = pit["db"]
                dist = H.HammingIndex(H.pack(dh[t])).dist(H.pack(qh[t])).astype(float)
                ddd = H.HammingIndex(H.pack(dh[t])).dist(H.pack(dh[t])).astype(float)
                np.fill_diagonal(ddd, np.inf)
                kk, _ = V.pick_k(meta, dst, ddd)
                r3 = V.t3(meta, qst, dst, dist)
                rec.setdefault("vote", []).append(V.vote(r3["order"], r3["yd"], kk))
                rec.setdefault("y3", []).append(r3["y"])
                rec.setdefault("st3", []).append(qst)
                # T7 scores
                sc, k, inner = t7_scores(F, F.P[t], ex, rows_of, lesion)
                per[f] = {"scores": {r: (v[0], v[1]) for r, v in sc.items()}, "k": k, "inner": inner}
            ap = np.concatenate(rec["ap"])
            g1 = np.concatenate(rec["pid1"])
            vote, y3 = np.concatenate(rec["vote"]), np.concatenate(rec["y3"])
            st3 = np.concatenate(rec["st3"])
            best = pickle.load(open(A.best, "rb"))
            bs = {s: v for f in range(5) for s, v in best[("merged", f)]["case_pred"].items()}
            b3 = np.array([bs[s] for s in st3])
            rng = np.random.default_rng(0)
            diffs = []
            for _ in range(A.boot):
                i = rng.integers(0, len(y3), len(y3))
                diffs.append(roc_auc_score(y3[i], vote[i]) - roc_auc_score(y3[i], b3[i]))
            res[name] = {"T1_mAP": H.bootstrap(g1, lambda i: np.nanmean(ap[i]), n=A.boot),
                         "T3_vote_auroc": float(roc_auc_score(y3, vote)),
                         "T3_diff_vs_best_sota": [float(roc_auc_score(y3, vote) - roc_auc_score(y3, b3)),
                                                  *np.percentile(diffs, [2.5, 97.5]).tolist()],
                         "T7_k": [per[f]["k"] for f in range(5)]}
            pickle.dump(per, open(sfile, "wb"))
            store[(t, D, seed)] = per
            json.dump(res, open(rp, "w"), indent=1, default=float)
            print(f"[{time.time() - t0:.0f}s] {name}: T1 mAP {res[name]['T1_mAP'][0]:.3f}, T3 {res[name]['T3_vote_auroc']:.3f}, "
                  f"k {res[name]['T7_k']}", flush=True)
    # seed ensembles (D = 2048) and the LOCO-filtered runs (seed 0, D = 2048; record reference)
    for t in ("content_A1+record", "content_A1_pc+record"):
        seeds = [store[(t, 2048, s)] for s in range(A.seeds2048)]
        ens = {}
        for f in range(5):
            ens[f] = {"scores": {r: (seeds[0][f]["scores"][r][0], np.mean([s_[f]["scores"][r][1] for s_ in seeds], 0))
                                 for r in ("query", "val")},
                      "inner": {x: float(np.mean([s_[f]["inner"].get(x, 0.0) for s_ in seeds])) for x in seeds[0][f]["inner"]}}
        store[(t, 2048, "ens")] = ens
    for t in ("record", "content_A1+record"):
        sfile = os.path.join(A.out, f"scores_loco_{t}.pkl")
        if os.path.exists(sfile):
            store[(t, "loco")] = pickle.load(open(sfile, "rb"))
            continue
        per = {}
        for f, F in folds.items():
            encode(F, feat[f], 2048, H.RP_SEED)
            sc, k, inner = t7_scores(F, F.P[t], ex, rows_of, lesion, loco=True)
            per[f] = {"scores": {r: (v[0], v[1]) for r, v in sc.items()}, "k": k, "inner": inner}
        pickle.dump(per, open(sfile, "wb"))
        store[(t, "loco")] = per
        print(f"[{time.time() - t0:.0f}s] LOCO {t}: k {[per[f]['k'] for f in range(5)]}", flush=True)
    # cases pickles (crop picai, fixed and tuned clinical weight)
    wlog = {}
    for key, per in store.items():
        tag = "_".join(str(x) for x in key).replace("|", "_")
        p = os.path.join(A.out, f"cases_{tag}.pkl")
        if os.path.exists(p):
            continue
        K = {}
        wlog[tag] = {}
        for f, F in folds.items():
            qi, s = per[f]["scores"]["query"]
            vi, vs = per[f]["scores"]["val"]
            keep = {}
            V.picai_items(F, qi, s, rows_of, lesion, keep=keep, all_studies=sorted(set(F.study[F.role == "query"])))
            cases = {c: sorted(x for x in ex if ex[x]["patient"] in set(sp[f"fold{f}"][c])) for c in ("train", "val", "test")}
            y = {c: [ex[x]["cspca"] for x in cases[c]] for c in cases}
            clin = PT.clinical_scores(rows, {}, cases, y, seed=f, fields=pf)
            mq, mv = {}, {}
            for i, v in zip(qi, s):
                mq[F.study[i]] = max(mq.get(F.study[i], 0.0), v)
            for i, v in zip(vi, vs):
                mv[F.study[i]] = max(mv.get(F.study[i], 0.0), v)
            img_val = [mv.get(x, 0.0) for x in cases["val"]]
            img_test = [mq.get(x, 0.0) for x in cases["test"]]
            w, wa = tune_w(F, f, per[f]["inner"], sp, ex, rows, pf)
            wlog[tag][f] = {"w": w, "lofo_auroc": wa}
            for st, ww in (("merged", 0.25), ("merged_tuned", w)):
                K[(st, f)] = {**keep, "case_pred": dict(zip(cases["test"], map(float, PT.merge(img_val, img_test, clin["val"],
                                                                                                 clin["test"], ww))))}
            cands = {x: ((len(rows_of[x]), 96, 96), []) for x in sorted(set(F.study[F.role == "query"]))}
            for i, v in zip(qi, s):
                cands[F.study[i]][1].append((F.items[i]["mask"], float(v)))
            K[("candidates", f)] = cands
        pickle.dump(K, open(p, "wb"))
        print(f"[{time.time() - t0:.0f}s] cases {tag}: w {[wlog[tag][f]['w'] for f in range(5)]}", flush=True)
    wp = os.path.join(A.out, "merge_weights.json")
    json.dump({**(json.load(open(wp)) if os.path.exists(wp) else {}), **wlog}, open(wp, "w"), indent=1)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sota/best_sota.yaml")
    ap.add_argument("--items", default="/data/hvdb/items")
    ap.add_argument("--out", default="/data/hvdb/confirm")
    ap.add_argument("--best", default="/data/sota/base/cv_clean_hknn_cases.pkl")
    ap.add_argument("--seeds2048", type=int, default=5)
    ap.add_argument("--seeds4096", type=int, default=3)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--t7-k", type=int, nargs="+", default=[10, 20, 40, 80])
    ap.add_argument("--workers", type=int, default=16)
    A = ap.parse_args()
    V.ARGS = A
    main()
