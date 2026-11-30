#!/usr/bin/env python3
"""Hypervector database, round 2: other image front ends for the content HV, per-centre standardisation, harder T2.

Same protocol, items and metrics as hvdb_eval.py (imported); new here:
  content sources   R = per-channel ResNet-18 (round 1 'content'), B = ProFound stage 1 (hvdb_pool_extra.py),
                    A = nnU-Net csPCa detector features (if <items>/nnunet_fold<f>.npy exist; out-of-fold per split)
  standardisation   'g' = one mean / std over the database items (round 1); 'pc' = per centre (mean / std of the
                    database items of the item's own centre; centre = acquisition metadata, never a label), a
                    site-bias fix fitted on the training folds only
  item types        record, content_<S>[_pc], content_<S>[_pc]+record (concatenated bits)
  T2 hard           ground-truth lesions vs best_sota false-positive candidates (instead of random normal regions),
                    same zone, 10-NN vote AUROC
Patients: k regions in {1, 3}; region HVs of the given type, gland content of the same source, clinical record.
T7: the neighbour-label scorer for every item type (hvdb_eval.t7), cases pickles for native_eval.py.

  python scripts/hvdb_eval2.py --out /data/hvdb/eval2 --t7
"""
import argparse
import json
import os
import pickle
import time

import numpy as np

import _path  # noqa: F401
import hvdb_eval as V
from mri_hdc import hvdb as H
from mri_hdc import patient as PT
from mri_hdc import rescorer as RS
from mri_hdc.pipeline import load_config


class CentreEncoder(H.ContentEncoder):
    """Sign random projection after per-centre standardisation (statistics from the database items only)."""

    def fit(self, X, centres, min_n=50):
        super().fit(X)
        self.stats = {}
        for c in np.unique(centres):
            m = centres == c
            if m.sum() >= min_n:
                self.stats[c] = (X[m].mean(0), X[m].std(0) + 1e-6)
        return self

    def zc(self, X, centres):
        out = np.empty_like(X, dtype=np.float32)
        for c in np.unique(centres):
            m = centres == c
            mu, sd = self.stats.get(c, (self.mu, self.sd))
            out[m] = (X[m] - mu) / sd
        return out

    def encode_c(self, X, centres):
        return (self.zc(X, centres) @ self.R > 0).astype(np.uint8)


def sources(items_dir, f, F, meta):
    """{name: (item descriptors, {study: gland descriptor})}."""
    out = {"R": (F.cfeat[:, :768], {s: v[:768] for s, v in meta["gland"].items()})}
    for name, key in (("B", "profound"), ("A", "nnunet"), ("A1", "nnunet1")):
        p = os.path.join(items_dir, f"{key}_fold{f}.npy")
        if os.path.exists(p):
            gl = pickle.load(open(os.path.join(items_dir, f"{key}_gland.pkl"), "rb"))
            if isinstance(gl, dict) and f in gl and isinstance(gl[f], dict):  # per-fold gland (model-dependent, A)
                gl = gl[f]
            out[name] = (np.load(p), gl)
    return out


def encode(F, src, D):
    """Packed HVs, bits, floats and encoders for every item type of fold F."""
    re = H.record_encoder(D, F.fields, [F.feats[i] for i in np.where(F.dbc)[0]])
    bits = {"record": H.encode_record(re, F.feats)}
    flo = {"record": F.rec_float}
    enc = {}
    nz = lambda A: A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    for s, (X, _) in src.items():
        e = CentreEncoder(X.shape[1], D, seed=H.RP_SEED).fit(X[F.db], F.centre[F.db])
        enc[s] = e
        bits[f"content_{s}"], flo[f"content_{s}"] = e.encode(X), e.z(X)
        bits[f"content_{s}_pc"], flo[f"content_{s}_pc"] = e.encode_c(X, F.centre), e.zc(X, F.centre)
    P = {k: H.pack(v) for k, v in bits.items()}
    for k in [k for k in bits if k.startswith("content_")]:
        P[f"{k}+record"] = np.concatenate([P[k], P["record"]], 1)
        flo[f"{k}+record"] = np.concatenate([nz(flo[k]), nz(flo["record"])], 1)
    rng = np.random.default_rng(99 + F.f)
    P["random"] = H.pack(rng.integers(0, 2, (len(F.items), D), dtype=np.uint8))
    F.bits, F.P, F.float, F.enc, F.re = bits, P, flo, enc, re
    return F


def patient_items(F, src, meta, rows, fields, D, kreg, roles, clin_cache, types):
    key = (F.f, D)
    if key not in clin_cache:
        allst = sorted(set(F.study))
        clin_cache[key] = dict(zip(allst, H.clinical_hv(rows, sorted(set(F.study[F.db])), allst, F.f, fields, D)))
    clin = clin_cache[key]
    out = {}
    for role in ("query", "db"):
        studies = sorted(set(F.study[F.role == role]))
        cen = np.array([meta["exams"][s]["centre"] for s in studies])
        gl = {}
        for s_, (_, g) in src.items():
            Xg = np.stack([g[s] for s in studies])
            gl[s_] = F.enc[s_].encode(Xg)
            gl[s_ + "_pc"] = F.enc[s_].encode_c(Xg, cen)
        by = {}
        for i in np.where((F.role == role) & (F.kind == "cand"))[0]:
            by.setdefault(F.study[i], []).append(i)
        hv = {t: [] for t in types if "+record" not in t}
        for j, s in enumerate(studies):
            c = sorted(by.get(s, []), key=lambda i: -F.conf[i])[:kreg]
            for t in hv:
                g = None if t == "record" else gl[t[len("content_"):]][j]
                hv[t].append(roles.patient(F.bits[t][c], g, clin[s]))
        hv = {t: np.stack(v) for t, v in hv.items()}
        for t in types:
            if "+record" in t:
                hv[t] = np.concatenate([hv[t.replace("+record", "")], hv["record"]], 1)
        out[role] = (np.array(studies), hv)
    return out


def main():
    t0 = time.time()
    cfg = load_config(A.config)
    fields = RS.NUM + list(cfg["rescorer"].get("extra_fields", []))
    pfields = cfg["patient"].get("fields")
    rows = PT.read_marksheet(os.path.join(cfg["paths"]["labels_dir"], "clinical_information", "marksheet.csv"))
    meta, data = V.load(A.items)
    os.makedirs(A.out, exist_ok=True)
    folds = {f: V.Fold(f, data[f], meta, fields) for f in range(5)}
    src = {f: sources(A.items, f, folds[f], meta) for f in folds}
    names = sorted(src[0])
    types = ["record"] + [f"content_{s}{p}{r}" for s in names for p in ("", "_pc") for r in ("", "+record")]
    res = {"sources": names, "types": types}
    rp = os.path.join(A.out, "hvdb2_results.json")
    for D in A.dims:
        for f, F in folds.items():
            encode(F, src[f], D)
        reg = res.setdefault("regions", {})
        for t in types + (["random"] if D == A.dims[0] else []):
            acc, accl, t2 = {}, {}, {"easy": [[], [], []], "hard": [[], [], []]}
            recall = []
            for f, F in folds.items():
                qi = np.where((F.role == "query") & (F.kind == "gt"))[0]
                di = np.where(F.db & np.isin(F.kind, ["gt", "cand"]))[0]
                dist = V.dist_hv(F.P[t], qi, di)
                r = V.t1(F, dist, qi, di)
                r["isup_q"], r["pid"] = F.isup[qi], F.patient[qi]
                for k, v in r.items():
                    if k != "top10":
                        acc.setdefault(k, []).append(v)
                if t != "random":
                    rl = V.t1(F, dist, qi, di, valid=F.centre[qi][:, None] != F.centre[di][None, :])
                    for k in ("p@10", "ap", "same_scanner", "base_scanner"):
                        accl.setdefault(k, []).append(rl[k])
                    if D == A.dims[0]:
                        rf = V.t1(F, V.dist_float(F.float[t], qi, di), qi, di)
                        recall.append(np.array([len(set(a) & set(b)) / 10 for a, b in zip(r["top10"], rf["top10"])]))
                        for k in ("p@10", "ap"):
                            accl.setdefault("float_" + k, []).append(rf[k])
                for mode, neg in (("easy", F.kind == "normal"), ("hard", (F.kind == "cand") & ~F.tp)):
                    pos = F.kind == "gt"
                    q2 = np.where((F.role == "query") & (pos | neg))[0]
                    d2 = np.where(F.db & (pos | neg))[0]
                    t2[mode][0].append(V.t2(F, V.dist_hv(F.P[t], q2, d2), q2, d2))
                    t2[mode][1].append(F.kind[q2] == "gt")
                    t2[mode][2].append(F.patient[q2])
            Aa = {k: np.concatenate(v) for k, v in acc.items()}
            L = {k: np.concatenate(v) for k, v in accl.items()}
            g = Aa["pid"]
            B = lambda fn: H.bootstrap(g, fn, n=A.boot)
            out = {f"p@{k}": B((lambda kk: lambda i: np.mean(Aa[kk][i]))(f"p@{k}")) for k in V.KS}
            out["mAP"] = B(lambda i: np.nanmean(Aa["ap"][i]))
            out["spearman_isup"] = B(lambda i: H.spearman(Aa["isup_q"][i], Aa["nbr_isup"][i]))
            for k in ("same_centre", "base_centre", "same_scanner", "base_scanner"):
                out[k] = B((lambda kk: lambda i: np.mean(Aa[kk][i]))(k))
            if L:
                out["loco_p@10"] = B(lambda i: np.mean(L["p@10"][i]))
                out["loco_mAP"] = B(lambda i: np.nanmean(L["ap"][i]))
                out["loco_same_scanner"] = B(lambda i: np.mean(L["same_scanner"][i]))
            if recall:
                rc = np.concatenate(recall)
                out["recall@10_vs_float"] = B(lambda i: np.mean(rc[i]))
                out["float_p@10"] = B(lambda i: np.mean(L["float_p@10"][i]))
                out["float_mAP"] = B(lambda i: np.nanmean(L["float_ap"][i]))
            for mode, (s2, y2, g2) in t2.items():
                s2, y2, g2 = np.concatenate(s2), np.concatenate(y2), np.concatenate(g2)
                out[f"T2_{mode}_auroc"] = H.bootstrap(g2, lambda i: H.auroc(y2[i], s2[i]), n=A.boot)
            reg[f"{t}|D{D}"] = out
            print(f"[{time.time() - t0:.0f}s] regions {t} D{D}: " + ", ".join(
                f"{k} {v[0]:.3f}" for k, v in out.items() if k in ("p@10", "mAP", "spearman_isup", "same_centre",
                                                                     "loco_p@10", "T2_easy_auroc", "T2_hard_auroc")),
                  flush=True)
        json.dump(res, open(rp, "w"), indent=1, default=float)
        roles, cc = H.Roles(D), {}
        for kreg in A.kreg:
            for f, F in folds.items():
                F.pit = patient_items(F, src[f], meta, rows, pfields, D, kreg, roles, cc, types)
            for t in types:
                acc = {}
                for f, F in folds.items():
                    qst, qh = F.pit["query"]
                    dst, dh = F.pit["db"]
                    qp, dp = H.pack(qh[t]), H.pack(dh[t])
                    dist = H.HammingIndex(dp).dist(qp).astype(np.float64)
                    ddd = H.HammingIndex(dp).dist(dp).astype(np.float64)
                    np.fill_diagonal(ddd, np.inf)
                    kk, _ = V.pick_k(meta, dst, ddd)
                    r = V.t3(meta, qst, dst, dist)
                    r["vote"] = V.vote(r["order"], r["yd"], kk)
                    cq = np.array([meta["exams"][s]["centre"] for s in qst])
                    cd = np.array([meta["exams"][s]["centre"] for s in dst])
                    rl = V.t3(meta, qst, dst, dist, valid=cq[:, None] != cd[None, :])
                    r["loco_p@10"], r["loco_vote"] = rl["p@10"], V.vote(rl["order"], rl["yd"], kk)
                    r["study"], r["k"] = qst, np.full(len(qst), kk)
                    r["pid"] = np.array([meta["exams"][s]["patient"] for s in qst])
                    for k, v in r.items():
                        if k not in ("order", "yd"):
                            acc.setdefault(k, []).append(v)
                Aa = {k: np.concatenate(v) for k, v in acc.items()}
                pos = Aa["y"] == 1
                B = lambda fn: H.bootstrap(Aa["pid"], fn, n=A.boot)
                out = {"p@10_cspca": B(lambda i: np.mean(Aa["p@10"][i][pos[i]])),
                       "agree@10": B(lambda i: np.mean(Aa["agree@10"][i])),
                       "gg_agree@10": B(lambda i: np.mean(Aa["gg_agree@10"][i])),
                       "vote_auroc": B(lambda i: H.auroc(Aa["y"][i], Aa["vote"][i])),
                       "loco_p@10_cspca": B(lambda i: np.mean(Aa["loco_p@10"][i][pos[i]])),
                       "loco_vote_auroc": B(lambda i: H.auroc(Aa["y"][i], Aa["loco_vote"][i])),
                       "same_centre": B(lambda i: np.mean(Aa["same_centre"][i])),
                       "base_centre": B(lambda i: np.mean(Aa["base_centre"][i])),
                       "same_scanner": B(lambda i: np.mean(Aa["same_scanner"][i])),
                       "base_scanner": B(lambda i: np.mean(Aa["base_scanner"][i])),
                       "k_vote_per_fold": [int(v[0]) for v in acc["k"]]}
                res.setdefault("patients", {})[f"{t}|D{D}|k{kreg}"] = out
                pickle.dump({"study": Aa["study"], "vote": Aa["vote"], "y": Aa["y"]},
                            open(os.path.join(A.out, f"patient_vote_{t}_D{D}_k{kreg}.pkl"), "wb"))
                print(f"[{time.time() - t0:.0f}s] patients {t} D{D} k{kreg}: " + ", ".join(
                    f"{k} {out[k][0]:.3f}" for k in ("p@10_cspca", "vote_auroc", "loco_vote_auroc", "same_centre")),
                      flush=True)
            json.dump(res, open(rp, "w"), indent=1, default=float)
        if A.t7 and D == A.dims[0]:
            V.TYPES = types
            V.t7(folds, meta, cfg, rows, D)
    json.dump(res, open(rp, "w"), indent=1, default=float)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sota/best_sota.yaml")
    ap.add_argument("--items", default="/data/hvdb/items")
    ap.add_argument("--out", default="/data/hvdb/eval2")
    ap.add_argument("--dims", type=int, nargs="+", default=[2048, 4096])
    ap.add_argument("--kreg", type=int, nargs="+", default=[1, 3])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--t7", action="store_true")
    ap.add_argument("--t7-k", type=int, nargs="+", default=[10, 20, 40, 80])
    ap.add_argument("--workers", type=int, default=16)
    A = ap.parse_args()
    V.ARGS = A
    main()
