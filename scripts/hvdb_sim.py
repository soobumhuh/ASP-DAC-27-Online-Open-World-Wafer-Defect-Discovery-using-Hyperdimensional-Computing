#!/usr/bin/env python3
"""Similarity-trained content hypervector (CPU): a small projection head on frozen region features, trained so that
regions of similar grade are close and the centre is hard to tell, binarised to D = 2048 bits (sign).

Inputs (frozen, cached): A1 = nnU-Net detector fold<f> decoder features pooled in the region (256; the detector
trained without fold f, as all HVDB A1 runs), optionally + per-channel ResNet-18 content (768).
Ordinal region class (labels used ONLY to train the head): 0 = benign / false-positive candidate in an exam without
cancer, 1 = non-csPCa region of an ISUP-1 exam (no ISUP-1 outlines exist in PI-CAI, so this is the closest proxy),
2 = ISUP 2, 3 = ISUP >= 3 (ground-truth lesions and true-positive candidates take the grade of their lesion).
Head: x (standardised) -> Linear 512 -> GELU -> Linear D -> tanh(beta z) during training (beta 1 -> 5),
sign at evaluation. Loss: supervised contrastive (temperature 0.1) with ordinal positives (same class) and
ordinal-weighted negatives (weight 1 + |class difference|). Variants:
  supcon    random batches
  xcentre   centre-balanced batches; positives = same class from OTHER centres only
  xcentre+grl  xcentre + gradient-reversal centre classifier on the embedding (lambda chosen on inner folds)
Protocol: outer fold f -> the head is trained on fold f's database items only (other folds); variant, input,
lambda and epochs are chosen by leave-one-database-fold-out inside them (metric: mean of all-centre and
cross-centre mAP of GT-lesion queries), then fixed; fold f's labels are never used before its final evaluation.
Baselines with identical items: SimHash (random projection) content_A1, content_A1+record.

  PYTHONPATH=scripts python scripts/hvdb_sim.py cv|loco|external|t7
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hvdb_eval as V  # noqa: E402
from mri_hdc import hvdb as H  # noqa: E402
from mri_hdc import rescorer as RS  # noqa: E402

ITEMS = "/data/hvdb/items"
OUT = "/data/hvdb/sim"
FIELDS = RS.NUM + ["a_mean", "a_p10", "rim"]
D = 2048
GRID = [{"variant": v, "inp": inp, "lam": lam, "epochs": ep}
        for v, lams in (("supcon", [0.0]), ("xcentre", [0.0]), ("xcentre+grl", [0.3, 1.0]))
        for lam in lams for inp in ("A1", "A1+R") for ep in (20, 60)]


def ordinal(F, meta):
    ex = meta["exams"]
    c = np.zeros(len(F.items), int)
    for i, it in enumerate(F.items):
        isup = int(it["isup"])
        if isup >= 3:
            c[i] = 3
        elif isup == 2:
            c[i] = 2
        elif ex[it["study"]]["case_isup"] == 1:
            c[i] = 1
    return c


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class Head(nn.Module):
    def __init__(self, din, n_centre, dropout=0.0):
        super().__init__()
        self.f = nn.Sequential(nn.Dropout(dropout), nn.Linear(din, 512), nn.GELU(), nn.Dropout(dropout), nn.Linear(512, D))
        self.c = nn.Sequential(nn.Linear(D, 64), nn.GELU(), nn.Linear(64, n_centre))

    def forward(self, x):
        return self.f(x)


def train_head(X, y, cen, cfg, seed=0, threads=16):
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    cu = np.unique(cen)
    ci = np.searchsorted(cu, cen)
    yt, ct = torch.tensor(y), torch.tensor(ci)
    m = Head(X.shape[1], len(cu), cfg.get("dropout", 0.0))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=cfg.get("wd", 1e-4))
    B, n = 256, len(X)
    steps = max(1, n // B)
    by_c = [np.where(ci == k)[0] for k in range(len(cu))]
    for ep in range(cfg["epochs"]):
        beta = 1 + 4 * ep / max(1, cfg["epochs"] - 1)
        for _ in range(steps):
            if cfg["variant"] == "supcon":
                b = rng.choice(n, B, replace=False)
            else:
                b = np.concatenate([rng.choice(ix, B // len(cu), replace=len(ix) < B // len(cu)) for ix in by_c])
            xb, yb, cb = Xt[b], yt[b], ct[b]
            z = torch.tanh(beta * m(xb))
            zn = nn.functional.normalize(z, dim=1)
            sim = zn @ zn.T / 0.1
            eye = torch.eye(len(b), dtype=torch.bool)
            pos = (yb[:, None] == yb[None, :]) & ~eye
            if cfg["variant"] != "supcon":
                pos &= cb[:, None] != cb[None, :]
            w = 1.0 + (yb[:, None] - yb[None, :]).abs().float()  # ordinal-weighted negatives
            w = torch.where(pos | eye, torch.ones_like(w), w)
            logits = sim.masked_fill(eye, -1e9)
            lse = torch.logsumexp(logits + torch.log(w), dim=1, keepdim=True)
            lp = logits - lse
            npos = pos.sum(1)
            ok = npos > 0
            loss = -(lp * pos).sum(1)[ok] / npos[ok]
            loss = loss.mean() if ok.any() else torch.zeros(())
            if cfg["variant"] == "xcentre+grl":
                loss = loss + nn.functional.cross_entropy(m.c(GRL.apply(z, cfg["lam"])), cb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    m.eval()

    def enc(Xn, float_out=False):
        with torch.no_grad():
            z = m(torch.tensor((Xn - mu) / sd, dtype=torch.float32)).numpy()
        return z if float_out else (z > 0).astype(np.uint8)
    return enc


def inputs(F, A1, inp):
    return A1 if inp == "A1" else np.concatenate([A1, F.cfeat[:, :768]], 1)


def t1_eval(F, P, qi, di, cross=False):
    dist = V.dist_hv(P, qi, di)
    valid = (F.centre[qi][:, None] != F.centre[di][None, :]) if cross else None
    return V.t1(F, dist, qi, di, valid=valid)


def inner_select(F, A1, cls, log):
    """Variant / input / lambda / epochs by leave-one-database-fold-out inside fold F's database items."""
    ef = np.array([F.meta_ex[s]["efold"] for s in F.study])
    dbg = sorted(set(ef[F.db]))
    score = {}
    for ci, cfg in enumerate(GRID):
        r = []
        for g in dbg:
            tr = np.where(F.db & np.isin(F.kind, ["gt", "cand"]) & (ef != g))[0]
            X = inputs(F, A1, cfg["inp"])
            enc = train_head(X[tr], cls[tr], F.centre[tr], cfg, seed=g)
            P = H.pack(enc(X))
            qi = np.where(F.db & (F.kind == "gt") & (ef == g))[0]
            di = tr
            a = np.nanmean(t1_eval(F, P, qi, di)["ap"])
            b = np.nanmean(t1_eval(F, P, qi, di, cross=True)["ap"])
            r.append((a + b) / 2)
        score[ci] = float(np.mean(r))
        log.write(f"fold {F.f} cfg {cfg}: inner {score[ci]:.4f}\n")
        log.flush()
    best = max(score, key=lambda k: (score[k], -k))
    return GRID[best], score


def boot_diff(groups, a, b, fn=np.nanmean, n=1000):
    return H.bootstrap(groups, lambda i: fn(a[i]) - fn(b[i]), n=n)


def cv(a):
    meta, data = V.load(ITEMS)
    os.makedirs(OUT, exist_ok=True)
    log = open(f"{OUT}/inner.log", "a")
    for f in [int(x) for x in a.folds.split(",")]:
        if os.path.exists(f"{OUT}/cv_f{f}.pkl"):
            continue
        per = {k: {} for k in ("sim", "simhash", "sim+record", "simhash+record", "sim_float")}
        t0 = time.time()
        F = V.Fold(f, data[f], meta, FIELDS)
        A1 = np.load(f"{ITEMS}/nnunet1_fold{f}.npy")
        cls = ordinal(F, meta)
        cfg, sc = inner_select(F, A1, cls, log)
        chosen = {"cfg": cfg, "inner": {str(GRID[k]): v for k, v in sc.items()}}
        X = inputs(F, A1, cfg["inp"])
        tr = np.where(F.db & np.isin(F.kind, ["gt", "cand"]))[0]
        enc = train_head(X[tr], cls[tr], F.centre[tr], cfg, seed=100 + f)
        Ps = H.pack(enc(X))
        Zf = enc(X, float_out=True)
        ce = H.ContentEncoder(A1.shape[1], D).fit(A1[F.db])
        Ph = H.pack(ce.encode(A1))
        re = H.record_encoder(D, FIELDS, [F.feats[i] for i in np.where(F.dbc)[0]])
        Pr = H.pack(H.encode_record(re, F.feats))
        bits = {"sim": Ps, "simhash": Ph, "record": Pr, "cls": cls}
        qi = np.where((F.role == "query") & (F.kind == "gt"))[0]
        di = np.where(F.db & np.isin(F.kind, ["gt", "cand"]))[0]
        for name, P in (("sim", Ps), ("simhash", Ph), ("sim+record", np.concatenate([Ps, Pr], 1)),
                        ("simhash+record", np.concatenate([Ph, Pr], 1))):
            r = t1_eval(F, P, qi, di)
            rc = t1_eval(F, P, qi, di, cross=True)
            for k in ("p@10", "ap", "nbr_isup", "same_centre", "base_centre"):
                per[name].setdefault(k, []).append(r[k])
            per[name].setdefault("x_ap", []).append(rc["ap"])
            per[name].setdefault("x_p@10", []).append(rc["p@10"])
            per[name].setdefault("isup_q", []).append(F.isup[qi])
            per[name].setdefault("pid", []).append(F.patient[qi])
        r = V.t1(F, V.dist_float(Zf, qi, di), qi, di)
        for k in ("p@10", "ap"):
            per["sim_float"].setdefault(k, []).append(r[k])
        pickle.dump({"per": per, "bits": bits, "chosen": chosen}, open(f"{OUT}/cv_f{f}.pkl", "wb"))
        print(f"fold {f}: chosen {cfg} ({time.time() - t0:.0f}s) sim mAP {np.nanmean(per['sim']['ap'][-1]):.3f} "
              f"simhash {np.nanmean(per['simhash']['ap'][-1]):.3f}", flush=True)
    if not all(os.path.exists(f"{OUT}/cv_f{f}.pkl") for f in range(5)):
        return
    R = {f: pickle.load(open(f"{OUT}/cv_f{f}.pkl", "rb")) for f in range(5)}
    res = {"chosen": {f: R[f]["chosen"] for f in range(5)}}
    pickle.dump({f: R[f]["bits"] for f in range(5)}, open(f"{OUT}/cv_bits.pkl", "wb"))
    A = {n: {k: np.concatenate([x for f in range(5) for x in R[f]["per"][n][k]]) for k in R[0]["per"][n]}
         for n in R[0]["per"]}
    g = A["sim"]["pid"]
    out = {}
    for n in ("sim", "simhash", "sim+record", "simhash+record"):
        x = A[n]
        out[n] = {"p@10": H.bootstrap(g, lambda i: np.mean(x["p@10"][i])), "mAP": H.bootstrap(g, lambda i: np.nanmean(x["ap"][i])),
                  "spearman": H.bootstrap(g, lambda i: H.spearman(x["isup_q"][i], x["nbr_isup"][i])),
                  "same_centre@10": H.bootstrap(g, lambda i: np.mean(x["same_centre"][i])),
                  "base_centre": float(np.mean(x["base_centre"])),
                  "cross_centre_mAP": H.bootstrap(g, lambda i: np.nanmean(x["x_ap"][i])),
                  "cross_centre_p@10": H.bootstrap(g, lambda i: np.mean(x["x_p@10"][i]))}
    for n, b in (("sim", "simhash"), ("sim+record", "simhash+record")):
        out[f"{n}_minus_{b}"] = {"p@10": boot_diff(g, A[n]["p@10"], A[b]["p@10"]), "mAP": boot_diff(g, A[n]["ap"], A[b]["ap"]),
                                 "cross_centre_mAP": boot_diff(g, A[n]["x_ap"], A[b]["x_ap"]),
                                 "same_centre@10": boot_diff(g, A[n]["same_centre"], A[b]["same_centre"]),
                                 "spearman": H.bootstrap(g, lambda i: H.spearman(A[n]["isup_q"][i], A[n]["nbr_isup"][i])
                                                         - H.spearman(A[b]["isup_q"][i], A[b]["nbr_isup"][i]))}
    out["binarising"] = {"float_p@10": H.bootstrap(g, lambda i: np.mean(A["sim_float"]["p@10"][i])),
                         "float_mAP": H.bootstrap(g, lambda i: np.nanmean(A["sim_float"]["ap"][i])),
                         "bits_minus_float_mAP": boot_diff(g, A["sim"]["ap"], A["sim_float"]["ap"])}
    res["cv"] = out
    json.dump(res, open(f"{OUT}/cv.json", "w"), indent=1, default=float)
    print(json.dumps(out, default=lambda x: round(float(x), 3))[:3000])


def modal_cfg():
    ch = json.load(open(f"{OUT}/cv.json"))["chosen"]
    cfgs = [json.dumps(v["cfg"], sort_keys=True) for v in ch.values()]
    return json.loads(max(set(cfgs), key=cfgs.count))


def loco(a):
    """Head-level leave-one-centre-out with the Round-5 LOCO detectors' features (detector trained without C)."""
    meta = pickle.load(open(f"{ITEMS}/fixed.pkl", "rb"))
    cfg = modal_cfg()
    out, per = {"cfg": cfg, "features": "nnunetL (Dataset504 detector trained without the held-out centre)"}, {}
    for c in ("PCNN", "RUMC", "ZGT"):
        F = V.Fold(c, pickle.load(open(f"{ITEMS}/loco_{c}.pkl", "rb")), meta, FIELDS)
        A1 = np.load(f"{ITEMS}/nnunetL_fold{c}.npy")
        cls = ordinal(F, meta)
        X = inputs(F, A1, cfg["inp"])
        tr = np.where(F.db & np.isin(F.kind, ["gt", "cand"]))[0]
        enc = train_head(X[tr], cls[tr], F.centre[tr], cfg, seed=7)
        Ps = H.pack(enc(X))
        Ph = H.pack(H.ContentEncoder(A1.shape[1], D).fit(A1[F.db]).encode(A1))
        Pr = H.pack(H.encode_record(H.record_encoder(D, FIELDS, [F.feats[i] for i in np.where(F.dbc)[0]]), F.feats))
        qi = np.where((F.role == "query") & (F.kind == "gt"))[0]
        di = tr
        for name, P in (("sim", Ps), ("simhash", Ph), ("sim+record", np.concatenate([Ps, Pr], 1)),
                        ("simhash+record", np.concatenate([Ph, Pr], 1))):
            r = t1_eval(F, P, qi, di)
            per.setdefault(name, {}).setdefault("ap", []).append(r["ap"])
            per[name].setdefault("p@10", []).append(r["p@10"])
            per[name].setdefault("pid", []).append(F.patient[qi])
            per[name].setdefault(c, {"mAP": float(np.nanmean(r["ap"])), "p@10": float(np.mean(r["p@10"]))})
    for name, d in per.items():
        g, ap, p10 = np.concatenate(d["pid"]), np.concatenate(d["ap"]), np.concatenate(d["p@10"])
        out[name] = {"mAP": H.bootstrap(g, lambda i: np.nanmean(ap[i])), "p@10": H.bootstrap(g, lambda i: np.mean(p10[i])),
                     **{c: d[c] for c in ("PCNN", "RUMC", "ZGT")}}
    for n, b in (("sim", "simhash"), ("sim+record", "simhash+record")):
        g = np.concatenate(per[n]["pid"])
        out[f"{n}_minus_{b}"] = {"mAP": boot_diff(g, np.concatenate(per[n]["ap"]), np.concatenate(per[b]["ap"]))}
    json.dump(out, open(f"{OUT}/loco.json", "w"), indent=1, default=float)
    print(json.dumps(out, default=lambda x: round(float(x), 3)))


def external(a):
    """Prostate158 / Liss candidates scored against the PI-CAI database of fold 0's item set (all 1,500 exams), the
    fold-0 head (trained on folds 1-4 database items) and the fold-0 detector features for the queries."""
    import csv
    from sklearn.metrics import roc_auc_score
    meta, data = V.load(ITEMS)
    F = V.Fold(0, data[0], meta, FIELDS)
    A1 = np.load(f"{ITEMS}/nnunet1_fold0.npy")
    cls = ordinal(F, meta)
    cfg = json.load(open(f"{OUT}/cv.json"))["chosen"]["0"]["cfg"]
    cfg = {**cfg, "inp": "A1"}  # external queries have no matching per-channel ResNet cache -> A1-only head
    tr = np.where(F.db & np.isin(F.kind, ["gt", "cand"]))[0]
    enc = train_head(A1[tr], cls[tr], F.centre[tr], cfg, seed=100)
    ce = H.ContentEncoder(A1.shape[1], D).fit(A1[F.db])
    db = np.where(np.isin(F.role, ["db", "query"]) & (F.kind == "cand"))[0]
    re = H.record_encoder(D, FIELDS, [F.feats[i] for i in np.where(F.dbc)[0]])
    Pr_db = H.pack(H.encode_record(re, [F.feats[i] for i in db]))
    Pdb = {"sim": H.pack(enc(A1[db])), "simhash": H.pack(ce.encode(A1[db]))}
    yd, zd, prior = F.tp[db].astype(float), F.zone[db], float(F.tp[db].mean())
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
        sc = {n: {} for n in ("sim", "simhash", "sim+record", "simhash+record")}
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
            Pq = {"sim": H.pack(enc(Xq)), "simhash": H.pack(ce.encode(Xq))}
            for n in sc:
                base = n.split("+")[0]
                qd = np.concatenate([Pq[base], Prq], 1) if "+record" in n else Pq[base]
                dd = np.concatenate([Pdb[base], Pr_db], 1) if "+record" in n else Pdb[base]
                dist = H.HammingIndex(dd).dist(qd).astype(float)
                sc[n][j["exam"]] = float(V.knn_scores(dist, yd, zq, zd, 40, prior).max())
        ks = sorted(labs)
        y = np.array([labs[k] for k in ks])
        rng = np.random.default_rng(0)
        draws = [d for d in (rng.integers(0, len(ks), len(ks)) for _ in range(2000)) if 0 < y[d].sum() < len(d)][:1000]
        o = {"n": len(ks), "n_pos": int(y.sum())}
        for n in sc:
            s = np.array([sc[n][k] for k in ks])
            o[n] = {"auroc": float(roc_auc_score(y, s)),
                    "ci95": np.percentile([roc_auc_score(y[d], s[d]) for d in draws], [2.5, 97.5]).tolist()}
        for n, b in (("sim", "simhash"), ("sim+record", "simhash+record")):
            s1, s2 = np.array([sc[n][k] for k in ks]), np.array([sc[b][k] for k in ks])
            dif = [roc_auc_score(y[d], s1[d]) - roc_auc_score(y[d], s2[d]) for d in draws]
            o[f"{n}_minus_{b}"] = [float(roc_auc_score(y, s1) - roc_auc_score(y, s2)), *np.percentile(dif, [2.5, 97.5]).tolist()]
        out[src] = o
        print(src, json.dumps(o, default=lambda x: round(float(x), 3)), flush=True)
    json.dump(out, open(f"{OUT}/external.json", "w"), indent=1, default=float)


def t7(a):
    """T7 (candidates scored only from database neighbours' labels) with sim+record vs simhash+record, cases pickles."""
    meta, data = V.load(ITEMS)
    from mri_hdc.pipeline import load_config
    from mri_hdc import patient as PT
    cfg = load_config("configs/sota/best_sota.yaml")
    rows = PT.read_marksheet("/data/picai_labels/clinical_information/marksheet.csv")
    bits = pickle.load(open(f"{OUT}/cv_bits.pkl", "rb"))
    folds = {}
    for f in range(5):
        F = V.Fold(f, data[f], meta, FIELDS)
        F.P = {"sim+record": np.concatenate([bits[f]["sim"], bits[f]["record"]], 1),
               "simhash+record": np.concatenate([bits[f]["simhash"], bits[f]["record"]], 1)}
        folds[f] = F
    V.ARGS = argparse.Namespace(out=OUT, t7_k=[10, 20, 40, 80], workers=16)
    V.TYPES = ["sim+record", "simhash+record"]
    V.t7(folds, meta, cfg, rows, D)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["cv", "loco", "external", "t7"])
    ap.add_argument("--folds", default="0,1,2,3,4")
    a = ap.parse_args()
    {"cv": cv, "loco": loco, "external": external, "t7": t7}[a.stage](a)
