#!/usr/bin/env python3
"""Hypervector database retrieval benchmark (one fixed, strictly out-of-fold benchmark) and retrieval levers (CPU).

Protocol: outer fold f; queries = fold f's items; database = the other folds' items (best_sota candidates of the
nested models + GT lesions, as in every HVDB round); same-patient neighbours excluded; every encoder (standardisation,
PCA, projection, level edges) is fitted on the database side only and uses no labels; no label-trained heads.
Lever settings are chosen per outer fold by leave-one-database-fold-out inside the database side (selection metric =
mean of grade-class mAP and other-centre-only grade-class mAP of GT-lesion queries), then fixed for fold f.
Image features: A1 = nnU-Net detector fold<f> decoder features pooled in the region (the detector was trained on the
database folds' labels - the A1 convention, stated as a caveat); R = frozen ImageNet ResNet-18 per channel (no labels).

Tasks / metrics (pooled over folds, patient-level bootstrap):
  lesion -> lesion   GT-lesion queries vs database GT + candidates; relevance = same grade class (0 benign / FP,
                     1 non-csPCa region of an ISUP-1 exam, 2 ISUP 2, 3 ISUP >= 3) and csPCa (class >= 2); p@10, mAP,
                     both for all centres and other-centre-only; ISUP Spearman (query ISUP vs mean neighbour ISUP);
                     same-centre share of the 10 neighbours; recall@10 of the binary search vs the float search
  patient -> patient top-1 candidate region (content + record) + gland content; csPCa (csPCa queries) and grade group
                     (all queries) p@10 / mAP
  patch -> patch     fixed 12 x 12 px gland grid patches (ResNet, no detection); lesion patches (>= 50% lesion) as
                     queries; lesion-patch p@10
Levers: (a) content / record weighting, (b) zone / size-band soft preference, (c) two-stage re-rank of the top 100
(float cosine; patch-cell set matching), (d) multi-vector regions (cell bit-vectors, Chamfer similarity) as the
search itself, (e) query expansion (majority of query + top-k bits), (f) PCA whitening before projection.

  PYTHONPATH=scripts python scripts/hvdb_retr.py run --fold 0 --feat a1     (per fold; then 'agg')
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hvdb_eval as V  # noqa: E402
import hvdb_sim as S  # noqa: E402
from mri_hdc import hvdb as H  # noqa: E402

OUT = os.environ.get("HVDB_RETR_OUT", "/data/hvdb/retr")
GLAND = os.environ.get("HVDB_GLAND", "/data/hvdb/items/nnunet1_gland.pkl")
D = 2048
DC = 1024  # bits per cell vector
MAXC = 48
FP = None


# ------------------------------------------------------------------ generic ranking metrics
def metrics(dist, rel, valid, k=10):
    """dist (q, n) float (lower = closer), rel (q, n) bool, valid (q, n) bool -> per-query p@k, AP, top-k idx."""
    d = np.where(valid, dist, np.inf)
    order = np.argsort(d, axis=1, kind="stable")
    nv = valid.sum(1)
    r = np.take_along_axis(rel & valid, order, 1).astype(float)
    r[np.arange(r.shape[1])[None, :] >= nv[:, None]] = 0
    hits = np.cumsum(r, 1)
    prec = hits / np.arange(1, r.shape[1] + 1)
    tot = r.sum(1)
    ap = np.where(tot > 0, (prec * r).sum(1) / np.maximum(tot, 1), np.nan)
    return r[:, :k].mean(1), ap, order[:, :k]


def ham(Pq, Pd):
    return H.HammingIndex(Pd).dist(Pq).astype(float)


def cos_dist(A, B):
    a = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    b = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
    return 1 - a @ b.T


class PCAWhite:
    def fit(self, X):
        self.mu = X.mean(0)
        U, s, Vt = np.linalg.svd(X - self.mu, full_matrices=False)
        self.W = Vt.T / (s / np.sqrt(len(X)) + 1e-3)
        return self

    def transform(self, X):
        return (X - self.mu) @ self.W


def simhash(Xfit, X, Dbits, seed=H.RP_SEED, pca=False):
    if pca:
        p = PCAWhite().fit(Xfit)
        Xfit, X = p.transform(Xfit), p.transform(X)
    ce = H.ContentEncoder(X.shape[1], Dbits, seed=seed).fit(Xfit)
    return H.pack(ce.encode(X)), ce.z(X)


# ------------------------------------------------------------------ cell sets (multi-vector regions, ResNet cells)
def cell_set(study, mask, rows):
    global FP
    if FP is None:
        FP = np.load("/data/hvdb/fe/resnet_l2_perchan.npy", mmap_mode="r")
    r = rows[study]
    K = np.zeros(len(r) * 96 * 96, bool)
    K[mask] = True
    K = K.reshape(len(r), 96, 96)
    out = []
    for j in np.where(K.any((1, 2)))[0]:
        ys, xs = np.nonzero(K[j])
        cells = np.unique(((ys + 0.5) * 28 / 96).astype(int) * 28 + ((xs + 0.5) * 28 / 96).astype(int))
        f = np.asarray(FP[r[j]], dtype=np.float32).reshape(3 * 128, 28 * 28)[:, cells].T
        out.append(f)
    X = np.concatenate(out)
    if len(X) > MAXC:
        X = X[np.random.default_rng(len(mask)).choice(len(X), MAXC, replace=False)]
    return X


def chamfer(Qc, Qseg, Dc, Dseg, chunk=24):
    """Bit cell sets: Qc (nq_cells, W) with sorted segment ids Qseg, Dc likewise -> (nq, nd) symmetric Chamfer
    distance (mean nearest-cell Hamming distance, both directions), computed in chunks of query regions."""
    qs = np.r_[0, np.flatnonzero(np.diff(Qseg)) + 1, len(Qseg)]
    ds = np.r_[0, np.flatnonzero(np.diff(Dseg)) + 1]
    dlen = np.diff(np.r_[ds, len(Dseg)])
    nq = len(qs) - 1
    out = np.zeros((nq, len(ds)))
    idx = H.HammingIndex(Dc)
    for a in range(0, nq, chunk):
        b = min(nq, a + chunk)
        dd = idx.dist(Qc[qs[a]:qs[b]]).astype(np.float32)  # (cells of these queries, all db cells)
        m_qd = np.minimum.reduceat(dd, ds, axis=1)
        loc = qs[a:b + 1] - qs[a]
        A = np.add.reduceat(m_qd, loc[:-1], axis=0) / np.diff(loc)[:, None]
        m_dq = np.minimum.reduceat(dd, loc[:-1], axis=0)
        B = np.add.reduceat(m_dq, ds, axis=1) / dlen[None, :]
        out[a:b] = 0.5 * (A + B)
    return out


# ------------------------------------------------------------------ one fold
def prepare(f, feat):
    meta, data = V.load(S.ITEMS) if not hasattr(prepare, "cache") else prepare.cache
    prepare.cache = (meta, data)
    F = V.Fold(f, data[f], meta, S.FIELDS)
    cls = S.ordinal(F, meta)
    ef = np.array([F.meta_ex[s]["efold"] for s in F.study])
    A = np.load(f"{S.ITEMS}/nnunet1_fold{f}.npy") if feat == "a1" else np.load(feat.format(f=f))
    Rn = F.cfeat[:, :768]
    reg = np.isin(F.kind, ["gt", "cand"]) & np.isin(F.role, ["query", "db"])
    return meta, F, cls, ef, A, Rn, reg


def lesion_dists(F, A, Rn, idx_fit, qi, di, cells, prm):
    """Distances (q, n) for a lever configuration prm."""
    Pa, Za = simhash(A[idx_fit], A, D, pca=prm.get("pca", False))
    re = H.record_encoder(D, S.FIELDS, [F.feats[i] for i in idx_fit if F.kind[i] == "cand"])
    Pr = H.pack(H.encode_record(re, F.feats))
    w = prm.get("w", 0.5)
    base = prm.get("base", "a1+rec")
    if base == "rec":
        d = ham(Pr[qi], Pr[di])
    elif base == "a1":
        d = ham(Pa[qi], Pa[di])
    elif base == "resnet":
        Pn, _ = simhash(Rn[idx_fit], Rn, D)
        d = ham(Pn[qi], Pn[di])
    elif base == "resnet+rec":
        Pn, _ = simhash(Rn[idx_fit], Rn, D)
        d = ham(Pn[qi], Pn[di]) + ham(Pr[qi], Pr[di])
    else:
        dq = Pa[qi]
        if prm.get("qe", 0):  # query expansion on the content bits: majority of query + its top-k content neighbours
            k = prm["qe"]
            d0 = 2 * w * ham(Pa[qi], Pa[di]) + 2 * (1 - w) * ham(Pr[qi], Pr[di])
            nn = np.argsort(d0, 1)[:, :k]
            bits = np.unpackbits(Pa.view(np.uint8), axis=1)
            q2 = np.stack([(bits[qi[j]] + bits[di[nn[j]]].sum(0)) * 2 > (k + 1) for j in range(len(qi))]).astype(np.uint8)
            dq = H.pack(q2)
        d = 2 * w * ham(dq, Pa[di]) + 2 * (1 - w) * ham(Pr[qi], Pr[di])
    if prm.get("zone", 0):
        d = d + prm["zone"] * D * (F.zone[qi][:, None] != F.zone[di][None, :])
    if prm.get("size", 0):
        ls = np.log(np.array([F.items[i]["size"] for i in range(len(F.items))], float))
        d = d + prm["size"] * D * np.abs(ls[qi][:, None] - ls[di][None, :])
    if prm.get("mv", 0):  # multi-vector search: blend in the cell-set Chamfer distance (scaled to D)
        d = (1 - prm["mv"]) * d + prm["mv"] * cells[1] * (D / DC) * 2
    if prm.get("rerank"):
        top = np.argsort(d, 1)[:, :100]
        if prm["rerank"] == "float":
            Zr = F.rec_float
            sec = w * cos_dist(Za[qi], Za[di]) + (1 - w) * cos_dist(Zr[qi], Zr[di])
        else:
            sec = cells[1]
        alpha = prm.get("alpha", 0.5)
        d2 = 1e6 + d  # beyond the re-ranked block the first-stage order is kept
        for j in range(len(qi)):
            t = top[j]
            r1 = np.argsort(np.argsort(d[j, t]))
            r2 = np.argsort(np.argsort(sec[j, t]))
            d2[j, t] = (1 - alpha) * r1 + alpha * r2
        d = d2
    return d, Pa, Za, Pr


def lesion_eval(F, cls, qi, di, d, extra=None):
    valid = F.patient[qi][:, None] != F.patient[di][None, :]
    rel_g = cls[qi][:, None] == cls[di][None, :]
    rel_c = (cls[qi][:, None] >= 2) & (cls[di][None, :] >= 2)
    xc = valid & (F.centre[qi][:, None] != F.centre[di][None, :])
    out = {}
    out["p10_grade"], out["ap_grade"], top = metrics(d, rel_g, valid)
    out["p10_cspca"], out["ap_cspca"], _ = metrics(d, rel_c, valid)
    out["xc_p10_grade"], out["xc_ap_grade"], _ = metrics(d, rel_g, xc)
    _, out["xc_ap_cspca"], _ = metrics(d, rel_c, xc)
    out["nbr_isup"] = F.isup[di][top].mean(1)
    out["same_centre"] = (F.centre[di][top] == F.centre[qi][:, None]).mean(1)
    out["isup_q"], out["pid"] = F.isup[qi], F.patient[qi]
    out["top"] = di[top]
    return out


def cells_for(F, items, rows):
    sets = [cell_set(F.study[i], F.items[i]["mask"], rows) for i in items]
    seg = np.concatenate([np.full(len(s), j) for j, s in enumerate(sets)])
    return np.concatenate(sets), seg


def run(a):
    os.makedirs(OUT, exist_ok=True)
    f = a.fold
    t0 = time.time()
    meta, F, cls, ef, A, Rn, reg = prepare(f, a.feat)
    d_ = np.load("/data/picai_all_masks.npz", mmap_mode="r")
    rows = {}
    for i in np.lexsort((np.asarray(d_["slice_z"]), np.asarray(d_["study_id"]))):
        rows.setdefault(int(d_["study_id"][i]), []).append(int(i))
    rows = {k: np.array(v) for k, v in rows.items()}
    dbm = F.db & np.isin(F.kind, ["gt", "cand"])
    # cell sets for all database / query regions once (ResNet, label-free), projected with encoders fitted per use
    need = np.where(reg)[0]
    cp = f"{OUT}/cells_f{f}.pkl"
    if os.path.exists(cp):
        CS = pickle.load(open(cp, "rb"))
    else:
        CS = {int(i): cell_set(F.study[i], F.items[i]["mask"], rows).astype(np.float16) for i in need}
        pickle.dump(CS, open(cp, "wb"))
    print(f"fold {f}: cell sets ready ({time.time() - t0:.0f}s)", flush=True)

    def cell_bits(fit_items, items):
        Xf = np.concatenate([CS[i] for i in fit_items]).astype(np.float32)
        ce = H.ContentEncoder(Xf.shape[1], DC, seed=H.RP_SEED + 9).fit(Xf)
        X = np.concatenate([CS[i] for i in items]).astype(np.float32)
        seg = np.concatenate([np.full(len(CS[i]), j) for j, i in enumerate(items)])
        return H.pack(ce.encode(X)), seg

    def cells_dist(fit_items, qi, di):
        Qc, Qs = cell_bits(fit_items, qi)
        Dc, Ds = cell_bits(fit_items, di)
        return Qc, chamfer(Qc, Qs, Dc, Ds)

    LEVERS = {
        "a_weight": [{"w": w} for w in (0.2, 0.35, 0.5, 0.65, 0.8)],
        "b_zone_size": [{"zone": z, "size": s} for z in (0, 0.05, 0.15) for s in (0, 0.02, 0.06)],
        "c_rerank_float": [{"rerank": "float", "alpha": al} for al in (0.25, 0.5, 0.75)],
        "c_rerank_cells": [{"rerank": "cells", "alpha": al} for al in (0.25, 0.5, 0.75)],
        "d_multivector": [{"mv": m} for m in (0.25, 0.5, 0.75, 1.0)],
        "e_query_exp": [{"qe": k} for k in (3, 5, 10)],
        "f_pca": [{"pca": True, "w": w} for w in (0.35, 0.5, 0.65)],
    }
    BASE = {"record": {"base": "rec"}, "a1": {"base": "a1"}, "a1+record": {"base": "a1+rec", "w": 0.5},
            "resnet": {"base": "resnet"}, "resnet+record": {"base": "resnet+rec"}}
    sel_score = lambda o: (np.nanmean(o["ap_grade"]) + np.nanmean(o["xc_ap_grade"])) / 2
    res = {"chosen": {}, "inner": {}, "per": {}}
    G = sorted(set(ef[dbm]))
    inner_cells = {}
    # ---- inner selection (leave-one-database-fold-out)
    for lever, grid in LEVERS.items():
        sc = []
        for prm in grid:
            r = []
            for g in G:
                fit = np.where(dbm & (ef != g))[0]
                qi = np.where(F.db & (F.kind == "gt") & (ef == g))[0]
                di = fit
                cells = None
                if "mv" in prm or prm.get("rerank") == "cells":
                    key = g
                    if key not in inner_cells:
                        inner_cells[key] = cells_dist(fit, qi, di)
                    cells = inner_cells[key]
                d, *_ = lesion_dists(F, A, Rn, fit, qi, di, cells, prm)
                r.append(sel_score(lesion_eval(F, cls, qi, di, d)))
            sc.append(float(np.mean(r)))
        best = int(np.argmax(sc))
        res["chosen"][lever], res["inner"][lever] = grid[best], sc
        print(f"fold {f} {lever}: inner {np.round(sc, 4).tolist()} -> {grid[best]} ({time.time() - t0:.0f}s)", flush=True)
    # ---- outer evaluation: baselines, each lever alone (chosen setting), combined v2
    fit = np.where(dbm)[0]
    qi = np.where((F.role == "query") & (F.kind == "gt"))[0]
    di = fit
    cells = cells_dist(fit, qi, di)
    combo = {"w": res["chosen"]["a_weight"]["w"]}
    for lever in ("b_zone_size", "f_pca", "e_query_exp"):
        if np.max(res["inner"][lever]) > np.max(res["inner"]["a_weight"]):
            combo.update(res["chosen"][lever])
    if np.max(res["inner"]["d_multivector"]) > np.max(res["inner"]["a_weight"]):
        combo.update(res["chosen"]["d_multivector"])
    rr = max(("c_rerank_float", "c_rerank_cells"), key=lambda k: np.max(res["inner"][k]))
    if np.max(res["inner"][rr]) > np.max(res["inner"]["a_weight"]):
        combo.update(res["chosen"][rr])
    res["chosen"]["v2_combined"] = combo
    configs = {**BASE, **{k: {**({"w": 0.5}), **v} for k, v in res["chosen"].items()}}
    timing = {}
    for name, prm in configs.items():
        t1 = time.perf_counter()
        d, Pa, Za, Pr = lesion_dists(F, A, Rn, fit, qi, di, cells, prm)
        timing[name] = (time.perf_counter() - t1) * 1000 / len(qi)
        o = lesion_eval(F, cls, qi, di, d)
        if name == "a1+record":  # recall@10 of binary vs float search (same weighting)
            fd = 0.5 * cos_dist(Za[qi], Za[di]) + 0.5 * cos_dist(F.rec_float[qi], F.rec_float[di])
            of = lesion_eval(F, cls, qi, di, fd)
            o["recall_bin_vs_float"] = np.array([len(set(x) & set(y)) / 10 for x, y in zip(o["top"], of["top"])])
            res["float_ref"] = {k: of[k] for k in ("ap_grade", "xc_ap_grade", "p10_grade")}
        res["per"][name] = {k: v for k, v in o.items() if k != "top"}
    res["ms_per_query_incl_encoding"] = timing
    # ---- patient -> patient (top-1 candidate content + record + gland content), levers a / e / f
    gl = pickle.load(open(GLAND, "rb"))[f]
    res["patient"] = patient_eval(F, A, gl, meta, res["chosen"])
    pickle.dump(res, open(f"{OUT}/res_f{f}.pkl", "wb"))
    print(f"fold {f} done ({time.time() - t0:.0f}s)", flush=True)


def patient_eval(F, A, gl, meta, chosen):
    ex = meta["exams"]
    out = {}
    roles = {}
    for role in ("query", "db"):
        st = sorted(set(F.study[(F.role == role)]))
        by = {}
        for i in np.where((F.role == role) & (F.kind == "cand"))[0]:
            by.setdefault(F.study[i], []).append(i)
        top = [max(by[s], key=lambda i: F.conf[i]) if s in by else -1 for s in st]
        roles[role] = (np.array(st), np.array(top))
    qst, qt = roles["query"]
    dst, dt = roles["db"]
    fit_items = np.where(F.db & np.isin(F.kind, ["gt", "cand"]))[0]
    y = lambda S_: np.array([ex[s]["cspca"] for s in S_])
    gg = lambda S_: np.array([ex[s]["gg"] for s in S_])
    pid = lambda S_: np.array([ex[s]["patient"] for s in S_])
    Gq = np.stack([gl[s] for s in qst])
    Gd = np.stack([gl[s] for s in dst])
    for name, prm in (("record", {"base": "rec"}), ("a1+record", {"w": 0.5}), ("weighted", chosen["a_weight"]),
                      ("pca", {**chosen["a_weight"], **chosen["f_pca"]}), ("+gland", {**chosen["a_weight"], "gland": True})):
        Pa, _ = simhash(A[fit_items], A, D, pca=prm.get("pca", False))
        re = H.record_encoder(D, S.FIELDS, [F.feats[i] for i in fit_items if F.kind[i] == "cand"])
        Pr = H.pack(H.encode_record(re, F.feats))
        zero = np.zeros(Pa.shape[1], Pa.dtype)
        pick = lambda P, t: np.stack([P[i] if i >= 0 else zero for i in t])
        w = prm.get("w", 0.5)
        if prm.get("base") == "rec":
            d = ham(pick(Pr, qt), pick(Pr, dt))
        else:
            d = 2 * w * ham(pick(Pa, qt), pick(Pa, dt)) + 2 * (1 - w) * ham(pick(Pr, qt), pick(Pr, dt))
        if prm.get("gland"):
            Pg, _ = simhash(Gd, np.concatenate([Gq, Gd]), D, seed=H.RP_SEED + 3)
            d = d + ham(Pg[:len(qst)], Pg[len(qst):])
        valid = pid(qst)[:, None] != pid(dst)[None, :]
        yq, yd, gq, gd = y(qst), y(dst), gg(qst), gg(dst)
        p_c, ap_c, _ = metrics(d, (yq[:, None] == 1) & (yd[None, :] == 1), valid)
        p_g, ap_g, _ = metrics(d, gq[:, None] == gd[None, :], valid)
        dv = np.where(valid, d, np.inf)
        nn = np.argsort(dv, 1, kind="stable")[:, :20]
        out[name] = {"p10_cspca": p_c[yq == 1], "ap_cspca": ap_c[yq == 1], "p10_gg": p_g, "ap_gg": ap_g,
                     "pid_pos": pid(qst)[yq == 1], "pid": pid(qst), "vote20": yd[nn].mean(1), "y": yq,
                     "fold": np.full(len(qst), F.f)}
    return out


def agg(a):
    R = {f: pickle.load(open(f"{OUT}/res_f{f}.pkl", "rb")) for f in range(5)}
    names = list(R[0]["per"])
    A = {n: {k: np.concatenate([R[f]["per"][n][k] for f in range(5)]) for k in R[0]["per"][n]} for n in names}
    g = A["a1+record"]["pid"]
    best_base = max(("record", "a1", "a1+record", "resnet", "resnet+record"), key=lambda n: np.nanmean(A[n]["ap_grade"]))
    out = {"chosen": {f: R[f]["chosen"] for f in range(5)}, "best_baseline": best_base, "lesion": {}, "patient": {},
           "ms_per_query": {n: float(np.mean([R[f]["ms_per_query_incl_encoding"][n] for f in range(5)])) for n in names}}
    for n in names:
        x = A[n]
        o = {m: H.bootstrap(g, (lambda kk: lambda i: np.nanmean(x[kk][i]))(m)) for m in
             ("p10_grade", "ap_grade", "p10_cspca", "ap_cspca", "xc_p10_grade", "xc_ap_grade", "xc_ap_cspca", "same_centre")}
        o["spearman_isup"] = H.bootstrap(g, lambda i: H.spearman(x["isup_q"][i], x["nbr_isup"][i]))
        if "recall_bin_vs_float" in x:
            o["recall@10_bin_vs_float"] = H.bootstrap(g, lambda i: np.mean(x["recall_bin_vs_float"][i]))
        if n != best_base:
            o["delta_vs_best_baseline"] = {m: S.boot_diff(g, x[m], A[best_base][m]) for m in ("ap_grade", "xc_ap_grade", "p10_grade", "ap_cspca")}
        out["lesion"][n] = o
    P = {n: {k: np.concatenate([R[f]["patient"][n][k] for f in range(5)]) for k in R[0]["patient"][n]} for n in R[0]["patient"]}
    for n, x in P.items():
        o = {"p10_cspca": H.bootstrap(x["pid_pos"], lambda i: np.mean(x["p10_cspca"][i])),
             "ap_cspca": H.bootstrap(x["pid_pos"], lambda i: np.nanmean(x["ap_cspca"][i])),
             "p10_gg": H.bootstrap(x["pid"], lambda i: np.mean(x["p10_gg"][i])),
             "ap_gg": H.bootstrap(x["pid"], lambda i: np.nanmean(x["ap_gg"][i]))}
        from sklearn.metrics import roc_auc_score
        import hvdb_metrics as HM
        o["vote20_auroc"] = H.bootstrap(x["pid"], lambda i: roc_auc_score(x["y"][i], x["vote20"][i]))
        o["vote20_ops"] = HM.op_points(x["vote20"], x["y"], x["fold"])
        o["vote20_raw_calibration"] = {k: v for k, v in HM.calib(x["vote20"], x["y"]).items() if k != "reliability"}
        if n != "a1+record":
            o["delta_ap_gg_vs_a1+record"] = S.boot_diff(x["pid"], x["ap_gg"], P["a1+record"]["ap_gg"])
            o["delta_ap_cspca_vs_a1+record"] = S.boot_diff(x["pid_pos"], x["ap_cspca"], P["a1+record"]["ap_cspca"])
        out["patient"][n] = o
    json.dump(out, open(f"{OUT}/benchmark.json", "w"), indent=1, default=float)
    for n in names:
        o = out["lesion"][n]
        print(f"{n:16s} mAP {o['ap_grade'][0]:.3f} xc {o['xc_ap_grade'][0]:.3f} p10 {o['p10_grade'][0]:.3f} cspca-mAP "
              f"{o['ap_cspca'][0]:.3f} same-c {o['same_centre'][0]:.3f} {out['ms_per_query'][n]:.1f} ms" +
              (f"  Δ mAP {o['delta_vs_best_baseline']['ap_grade'][0]:+.3f} [{o['delta_vs_best_baseline']['ap_grade'][1]:+.3f}, {o['delta_vs_best_baseline']['ap_grade'][2]:+.3f}]" if "delta_vs_best_baseline" in o else ""))
    for n, o in out["patient"].items():
        print("patient", n, {k: round(v[0], 3) for k, v in o.items() if isinstance(v, tuple)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "agg"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--feat", default="a1", help="'a1' or a path pattern like /data/x/feat_fold{f}.npy (new detector)")
    a = ap.parse_args()
    {"run": run, "agg": agg}[a.stage](a)
