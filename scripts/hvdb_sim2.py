#!/usr/bin/env python3
"""Similarity-trained image hypervector, round 9: cross-fitted database embeddings + regularisation (CPU).

Pre-specified design (fixed before any outer-fold evaluation):
  input        A1 region features only (nnU-Net detector of the fold, 256); external sets use the same input
  cross-fit    inside an outer training set with database parts P (the four other CV folds; for LOCO the two other
               centres), one head per part p trained on the other parts (same initial weights and batch seed for every
               head so their output spaces stay aligned). A database item of part p is embedded by the head that left
               p out; everything else (query fold, validation exams, external exams) by the MEAN of the heads' pre-sign
               outputs, then sign. Goal: database items and new queries come from the same distribution.
  arms         regularisation searched on inner folds only (12 random configurations + the Round-8-like
               configuration): weight decay {1e-4, 1e-2}, dropout {0, 0.3}, head {MLP, linear}, epochs {10, 30},
               soft ordinal positives (adjacent class = 0.3 positive) {off, on}, Gaussian feature noise {0, 0.2},
               residual mix {none, half: 1,024 trained bits || 1,024 random-projection bits}
  inner metric mean of (a) cross-centre mAP of GT-lesion queries and (b) average precision of candidates scored by a
               zone-filtered 20-NN TP vote, on the held-out inner fold with an inner cross-fitted database
Prostate158 / Liss are never used for selection. Baselines: random projection (SimHash) and the Round-8 head (cv_f*.pkl).

  PYTHONPATH=scripts python scripts/hvdb_sim2.py cv --folds 0     (then cv with all folds done -> aggregate)
  PYTHONPATH=scripts python scripts/hvdb_sim2.py loco|external|t7
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hvdb_eval as V  # noqa: E402
import hvdb_sim as S  # noqa: E402
from mri_hdc import hvdb as H  # noqa: E402

OUT = "/data/hvdb/sim2"
D = 2048
R8 = {"wd": 1e-4, "dropout": 0.0, "arch": "mlp", "epochs": 60, "soft": 0, "noise": 0.0, "mix": 0, "variant": "supcon"}


def grid(seed=0, n=12):
    rng = np.random.default_rng(seed)
    space = {"wd": [1e-4, 1e-2], "dropout": [0.0, 0.3], "arch": ["mlp", "linear"], "epochs": [10, 30], "soft": [0, 1],
             "noise": [0.0, 0.2], "mix": [0, 1], "variant": ["supcon", "xcentre"]}
    out = [R8]
    while len(out) < n + 1:
        c = {k: v[rng.integers(len(v))] for k, v in space.items()}
        if c not in out:
            out.append(c)
    return out


def train(X, y, cen, cfg, seed=0):
    """Returns f(X) -> pre-sign outputs (n, Dh). Same initial weights / batch order for a given seed."""
    torch.manual_seed(seed)
    torch.set_num_threads(8)
    rng = np.random.default_rng(seed)
    Dh = D // 2 if cfg["mix"] else D
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    cu = np.unique(cen)
    ci = np.searchsorted(cu, cen)
    yt, ct = torch.tensor(y), torch.tensor(ci)
    if cfg["arch"] == "linear":
        m = nn.Sequential(nn.Dropout(cfg["dropout"]), nn.Linear(X.shape[1], Dh))
    else:
        m = nn.Sequential(nn.Dropout(cfg["dropout"]), nn.Linear(X.shape[1], 512), nn.GELU(), nn.Dropout(cfg["dropout"]),
                          nn.Linear(512, Dh))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=cfg["wd"])
    B, n = 256, len(X)
    by_c = [np.where(ci == k)[0] for k in range(len(cu))]
    for ep in range(cfg["epochs"]):
        beta = 1 + 4 * ep / max(1, cfg["epochs"] - 1)
        m.train()
        for _ in range(max(1, n // B)):
            b = rng.choice(n, min(B, n), replace=False) if cfg["variant"] == "supcon" else \
                np.concatenate([rng.choice(ix, B // len(cu), replace=len(ix) < B // len(cu)) for ix in by_c])
            xb, yb, cb = Xt[b], yt[b], ct[b]
            if cfg["noise"]:
                xb = xb + cfg["noise"] * torch.randn_like(xb)
            zn = nn.functional.normalize(torch.tanh(beta * m(xb)), dim=1)
            sim = zn @ zn.T / 0.1
            eye = torch.eye(len(b), dtype=torch.bool)
            dif = (yb[:, None] - yb[None, :]).abs()
            pw = (dif == 0).float() + (0.3 * (dif == 1).float() if cfg["soft"] else 0)
            if cfg["variant"] == "xcentre":
                pw = pw * (cb[:, None] != cb[None, :]).float()
            pw = pw.masked_fill(eye, 0)
            w = torch.where(pw > 0, torch.ones_like(dif, dtype=torch.float), 1.0 + dif.float()).masked_fill(eye, 1)
            logits = sim.masked_fill(eye, -1e9)
            lp = logits - torch.logsumexp(logits + torch.log(w), 1, keepdim=True)
            tot = pw.sum(1)
            ok = tot > 0
            loss = (-(lp * pw).sum(1)[ok] / tot[ok]).mean() if ok.any() else torch.zeros((), requires_grad=True)
            opt.zero_grad()
            loss.backward()
            opt.step()
    m.eval()

    def f(Xn):
        with torch.no_grad():
            return m(torch.tensor((Xn - mu) / sd, dtype=torch.float32)).numpy()
    return f


def crossfit_bits(X, cls, cen, part, train_parts, train_mask, cfg, seed, simhash_enc=None):
    """Bits for every item: items in a training part -> the head that left that part out; others -> mean of heads."""
    heads = {}
    for p in train_parts:
        tr = np.where(train_mask & np.isin(part, [q for q in train_parts if q != p]))[0]
        heads[p] = train(X[tr], cls[tr], cen[tr], cfg, seed=seed)
    Z = np.mean([h(X) for h in heads.values()], 0)
    for p, h in heads.items():
        m = np.isin(part, [p])
        if m.any():
            Z[m] = h(X[m])
    bits = (Z > 0).astype(np.uint8)
    if cfg["mix"]:
        bits = np.concatenate([bits, simhash_enc.encode(X)], 1)
    return H.pack(bits)


def knn_ap(F, P, qi, di, k=20):
    s = V.knn_scores(V.dist_hv(P, qi, di), F.tp[di].astype(float), F.zone[qi], F.zone[di], k, float(F.tp[di].mean()))
    y = F.tp[qi]
    return float(average_precision_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def inner_select(F, A1, cls, ef, log):
    G = sorted(set(ef[F.db]))
    sh = H.ContentEncoder(A1.shape[1], D // 2, seed=H.RP_SEED + 5).fit(A1[F.db])
    sc = {}
    for ci, cfg in enumerate(grid()):
        r = []
        for g in G:
            T = [p for p in G if p != g]
            mask = F.db & np.isin(F.kind, ["gt", "cand"])
            P = crossfit_bits(A1, cls, F.centre, ef, T, mask & (ef != g), cfg, seed=11, simhash_enc=sh)
            dbi = np.where(mask & np.isin(ef, T))[0]
            q = np.where(F.db & (F.kind == "gt") & (ef == g))[0]
            a = np.nanmean(S.t1_eval(F, P, q, dbi, cross=True)["ap"])
            qc = np.where(F.db & (F.kind == "cand") & (ef == g))[0]
            b = knn_ap(F, P, qc, np.where(F.dbc & np.isin(ef, T))[0])
            r.append((a + b) / 2)
        sc[ci] = float(np.nanmean(r))
        log.write(f"fold {F.f} cfg {cfg}: {sc[ci]:.4f}\n")
        log.flush()
    best = max(sc, key=lambda k: (sc[k], -k))
    return grid()[best], sc


def fold_bits(F, A1, cls, ef, cfg, seed=21):
    G = sorted(set(ef[F.db]))
    sh = H.ContentEncoder(A1.shape[1], D // 2, seed=H.RP_SEED + 5).fit(A1[F.db])
    mask = F.db & np.isin(F.kind, ["gt", "cand"])
    return crossfit_bits(A1, cls, F.centre, ef, G, mask, cfg, seed, simhash_enc=sh)


def cv(a):
    meta, data = V.load(S.ITEMS)
    os.makedirs(OUT, exist_ok=True)
    log = open(f"{OUT}/inner.log", "a")
    for f in [int(x) for x in a.folds.split(",")]:
        if os.path.exists(f"{OUT}/cv_f{f}.pkl"):
            continue
        t0 = time.time()
        F = V.Fold(f, data[f], meta, S.FIELDS)
        A1 = np.load(f"{S.ITEMS}/nnunet1_fold{f}.npy")
        cls = S.ordinal(F, meta)
        ef = np.array([F.meta_ex[s]["efold"] for s in F.study])
        cfg, sc = inner_select(F, A1, cls, ef, log)
        P = fold_bits(F, A1, cls, ef, cfg)
        r8 = pickle.load(open(f"{S.OUT}/cv_f{f}.pkl", "rb"))["bits"]
        qi = np.where((F.role == "query") & (F.kind == "gt"))[0]
        di = np.where(F.db & np.isin(F.kind, ["gt", "cand"]))[0]
        per = {}
        for name, PP in (("new", P), ("r8", r8["sim"]), ("simhash", r8["simhash"]),
                         ("new+record", np.concatenate([P, r8["record"]], 1)), ("simhash+record", np.concatenate([r8["simhash"], r8["record"]], 1)),
                         ("r8+record", np.concatenate([r8["sim"], r8["record"]], 1))):
            r = S.t1_eval(F, PP, qi, di)
            rc = S.t1_eval(F, PP, qi, di, cross=True)
            per[name] = {"p@10": r["p@10"], "ap": r["ap"], "nbr_isup": r["nbr_isup"], "same_centre": r["same_centre"],
                         "base_centre": r["base_centre"], "x_ap": rc["ap"], "isup_q": F.isup[qi], "pid": F.patient[qi]}
        pickle.dump({"per": per, "bits": P, "record": r8["record"], "chosen": {"cfg": cfg, "inner": {str(k): v for k, v in sc.items()}}},
                    open(f"{OUT}/cv_f{f}.pkl", "wb"))
        print(f"fold {f}: {cfg} ({time.time() - t0:.0f}s) new mAP {np.nanmean(per['new']['ap']):.3f} r8 "
              f"{np.nanmean(per['r8']['ap']):.3f} simhash {np.nanmean(per['simhash']['ap']):.3f}", flush=True)
    if not all(os.path.exists(f"{OUT}/cv_f{f}.pkl") for f in range(5)):
        return
    R = {f: pickle.load(open(f"{OUT}/cv_f{f}.pkl", "rb")) for f in range(5)}
    A = {n: {k: np.concatenate([R[f]["per"][n][k] for f in range(5)]) for k in R[0]["per"][n]} for n in R[0]["per"]}
    g = A["new"]["pid"]
    out = {"chosen": {f: R[f]["chosen"]["cfg"] for f in range(5)}}
    for n in A:
        x = A[n]
        out[n] = {"p@10": H.bootstrap(g, lambda i: np.mean(x["p@10"][i])), "mAP": H.bootstrap(g, lambda i: np.nanmean(x["ap"][i])),
                  "spearman": H.bootstrap(g, lambda i: H.spearman(x["isup_q"][i], x["nbr_isup"][i])),
                  "same_centre@10": H.bootstrap(g, lambda i: np.mean(x["same_centre"][i])),
                  "cross_centre_mAP": H.bootstrap(g, lambda i: np.nanmean(x["x_ap"][i])), "base_centre": float(np.mean(x["base_centre"]))}
    for n, b in (("new", "simhash"), ("new", "r8"), ("new+record", "simhash+record")):
        out[f"{n} - {b}"] = {"mAP": S.boot_diff(g, A[n]["ap"], A[b]["ap"]), "p@10": S.boot_diff(g, A[n]["p@10"], A[b]["p@10"]),
                             "cross_centre_mAP": S.boot_diff(g, A[n]["x_ap"], A[b]["x_ap"]),
                             "same_centre@10": S.boot_diff(g, A[n]["same_centre"], A[b]["same_centre"])}
    json.dump(out, open(f"{OUT}/cv.json", "w"), indent=1, default=float)
    print(json.dumps(out, default=lambda x: round(float(x), 3))[:2500])


def modal_cfg():
    ch = json.load(open(f"{OUT}/cv.json"))["chosen"]
    s = [json.dumps(v, sort_keys=True) for v in ch.values()]
    return json.loads(max(set(s), key=s.count))


def loco(a):
    meta = pickle.load(open(f"{S.ITEMS}/fixed.pkl", "rb"))
    cfg = modal_cfg()
    per, out = {}, {"cfg": cfg}
    r8cfg = S.modal_cfg() if os.path.exists(f"{S.OUT}/cv.json") else None
    for c in ("PCNN", "RUMC", "ZGT"):
        F = V.Fold(c, pickle.load(open(f"{S.ITEMS}/loco_{c}.pkl", "rb")), meta, S.FIELDS)
        A1 = np.load(f"{S.ITEMS}/nnunetL_fold{c}.npy")
        cls = S.ordinal(F, meta)
        P = fold_bits(F, A1, cls, F.centre, cfg)
        qi = np.where((F.role == "query") & (F.kind == "gt"))[0]
        di = np.where(F.db & np.isin(F.kind, ["gt", "cand"]))[0]
        Ph = H.pack(H.ContentEncoder(A1.shape[1], D).fit(A1[F.db]).encode(A1))
        X = A1 if r8cfg["inp"] == "A1" else np.concatenate([A1, F.cfeat[:, :768]], 1)
        enc = S.train_head(X[di], cls[di], F.centre[di], r8cfg, seed=7)
        for name, PP in (("new", P), ("simhash", Ph), ("r8", H.pack(enc(X)))):
            r = S.t1_eval(F, PP, qi, di)
            per.setdefault(name, {"ap": [], "pid": []})
            per[name]["ap"].append(r["ap"]), per[name]["pid"].append(F.patient[qi])
            per[name][c] = float(np.nanmean(r["ap"]))
    for n, d in per.items():
        g, ap = np.concatenate(d["pid"]), np.concatenate(d["ap"])
        out[n] = {"mAP": H.bootstrap(g, lambda i: np.nanmean(ap[i])), **{c: d[c] for c in ("PCNN", "RUMC", "ZGT")}}
    g = np.concatenate(per["new"]["pid"])
    for b in ("simhash", "r8"):
        out[f"new - {b}"] = S.boot_diff(g, np.concatenate(per["new"]["ap"]), np.concatenate(per[b]["ap"]))
    json.dump(out, open(f"{OUT}/loco.json", "w"), indent=1, default=float)
    print(json.dumps(out, default=lambda x: round(float(x), 3)))


def external(a):
    import csv
    from sklearn.metrics import roc_auc_score
    meta, data = V.load(S.ITEMS)
    F = V.Fold(0, data[0], meta, S.FIELDS)
    A1 = np.load(f"{S.ITEMS}/nnunet1_fold0.npy")
    cls = S.ordinal(F, meta)
    ef = np.array([F.meta_ex[s]["efold"] for s in F.study])
    cfg = json.load(open(f"{OUT}/cv.json"))["chosen"]["0"]
    G = sorted(set(ef[F.db]))
    sh = H.ContentEncoder(A1.shape[1], D // 2, seed=H.RP_SEED + 5).fit(A1[F.db])
    mask = F.db & np.isin(F.kind, ["gt", "cand"])
    heads = {p: train(A1[np.where(mask & np.isin(ef, [q for q in G if q != p]))[0]],
                      cls[np.where(mask & np.isin(ef, [q for q in G if q != p]))[0]],
                      F.centre[np.where(mask & np.isin(ef, [q for q in G if q != p]))[0]], cfg, seed=21) for p in G}

    def emb(X, part=None):
        Z = heads[part](X) if part is not None else np.mean([h(X) for h in heads.values()], 0)
        b = (Z > 0).astype(np.uint8)
        return H.pack(np.concatenate([b, sh.encode(X)], 1) if cfg["mix"] else b)
    db = np.where(np.isin(F.role, ["db", "query"]) & (F.kind == "cand"))[0]
    Pdb = np.zeros((len(db), D // 64), np.uint64)
    for p in G + [None]:
        sel = np.isin(ef[db], [p]) & (F.role[db] == "db") if p is not None else (F.role[db] == "query")
        if sel.any():
            Pdb[sel] = emb(A1[db[sel]], p)
    re = H.record_encoder(D, S.FIELDS, [F.feats[i] for i in np.where(F.dbc)[0]])
    Pr_db = H.pack(H.encode_record(re, [F.feats[i] for i in db]))
    ce = H.ContentEncoder(A1.shape[1], D).fit(A1[F.db])
    Ph_db = H.pack(ce.encode(A1[db]))
    yd, zd, prior = F.tp[db].astype(float), F.zone[db], float(F.tp[db].mean())
    r8 = json.load(open(f"{S.OUT}/external.json"))
    out = {"cfg": cfg}
    for src in ("p158", "liss"):
        jobs = pickle.load(open(f"/data/hvdb/store/jobs_{src}.pkl", "rb"))
        feats = {r["exam"]: r for r in pickle.load(open(f"/data/hvdb/store/feat_{src}_0.pkl", "rb"))}
        labs = {}
        if src == "liss":
            lab = {r["pds"]: r for r in csv.DictReader(open("/data/liss_work/labels_deid.csv"))}
            for j in jobs:
                r = lab.get("PDS" + j["exam"].split("_")[1], {})
                if r.get("gg") not in (None, ""):
                    labs[j["exam"]] = int(float(r["gg"]) >= 2)
        else:
            import SimpleITK as sitk
            for j in jobs:
                p = f"/data/sota/external/prostate158/labels/{j['exam']}.nii.gz"
                if os.path.exists(p):
                    labs[j["exam"]] = int((sitk.GetArrayFromImage(sitk.ReadImage(p)) > 0).any())
        sc = {n: {} for n in ("new", "simhash", "new+record", "simhash+record")}
        for j in jobs:
            if j["exam"] not in labs:
                continue
            if not j["regions"]:
                for n in sc:
                    sc[n][j["exam"]] = 0.0
                continue
            Xq = feats[j["exam"]]["regions"].astype(np.float32)
            zq = np.array([r["zone"] for r in j["regions"]])
            Prq = H.pack(H.encode_record(re, [r["feats"] for r in j["regions"]]))
            Q = {"new": emb(Xq), "simhash": H.pack(ce.encode(Xq))}
            DBs = {"new": Pdb, "simhash": Ph_db}
            for n in sc:
                base = n.split("+")[0]
                qd = np.concatenate([Q[base], Prq], 1) if "+record" in n else Q[base]
                dd = np.concatenate([DBs[base], Pr_db], 1) if "+record" in n else DBs[base]
                sc[n][j["exam"]] = float(V.knn_scores(H.HammingIndex(dd).dist(qd).astype(float), yd, zq, zd, 40, prior).max())
        ks = sorted(labs)
        y = np.array([labs[k] for k in ks])
        rng = np.random.default_rng(0)
        draws = [d for d in (rng.integers(0, len(ks), len(ks)) for _ in range(2000)) if 0 < y[d].sum() < len(d)][:1000]
        o = {"n": len(ks), "n_pos": int(y.sum()), "r8": {"sim": r8[src]["sim"]["auroc"], "sim+record": r8[src]["sim+record"]["auroc"]}}
        for n in sc:
            s = np.array([sc[n][k] for k in ks])
            o[n] = {"auroc": float(roc_auc_score(y, s)), "ci95": np.percentile([roc_auc_score(y[d], s[d]) for d in draws], [2.5, 97.5]).tolist()}
        for n, b in (("new", "simhash"), ("new+record", "simhash+record")):
            s1, s2 = np.array([sc[n][k] for k in ks]), np.array([sc[b][k] for k in ks])
            dif = [roc_auc_score(y[d], s1[d]) - roc_auc_score(y[d], s2[d]) for d in draws]
            o[f"{n} - {b}"] = [float(roc_auc_score(y, s1) - roc_auc_score(y, s2)), *np.percentile(dif, [2.5, 97.5]).tolist()]
        out[src] = o
        print(src, json.dumps(o, default=lambda x: round(float(x), 3)), flush=True)
    json.dump(out, open(f"{OUT}/external.json", "w"), indent=1, default=float)


def t7(a):
    meta, data = V.load(S.ITEMS)
    from mri_hdc.pipeline import load_config
    from mri_hdc import patient as PT
    cfg = load_config("configs/sota/best_sota.yaml")
    rows = PT.read_marksheet("/data/picai_labels/clinical_information/marksheet.csv")
    folds = {}
    for f in range(5):
        F = V.Fold(f, data[f], meta, S.FIELDS)
        r = pickle.load(open(f"{OUT}/cv_f{f}.pkl", "rb"))
        F.P = {"new+record": np.concatenate([r["bits"], r["record"]], 1)}
        folds[f] = F
    V.ARGS = argparse.Namespace(out=OUT, t7_k=[10, 20, 40, 80], workers=16)
    V.TYPES = ["new+record"]
    V.t7(folds, meta, cfg, rows, D)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["cv", "loco", "external", "t7"])
    ap.add_argument("--folds", default="0,1,2,3,4")
    a = ap.parse_args()
    {"cv": cv, "loco": loco, "external": external, "t7": t7}[a.stage](a)
