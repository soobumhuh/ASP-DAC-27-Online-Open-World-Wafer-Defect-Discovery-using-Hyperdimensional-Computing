#!/usr/bin/env python3
"""Metrics for what the hypervector database is for (beyond AUROC). CPU only; store v1 untouched; out-of-fold.

A  retrieval  extended metrics on the fixed lesion -> lesion benchmark (hvdb_retr.py protocol): nDCG@10 with graded
              ordinal relevance (gain 2 same grade class, 1 adjacent class, 0 otherwise), hit@1/5/10 and MRR (same
              grade class), recall@10/50/100 (same grade class), all centres and other-centre-only. Configurations:
              record, A1 content, A1 + record (store v1), ResNet + record, A1 + record + query expansion (k 10).
   scoring    patient neighbour vote (fraction of csPCa among the patient's neighbours; eval round 2 patient
              vectors) vs best_sota: AUROC, AP, specificity / biopsies avoided / missed csPCa at 90% and 95%
              sensitivity with the threshold taken from the OTHER folds, decision-curve net benefit at
              thresholds 0.05 / 0.10 / 0.20 / 0.30 and calibration (Brier, ECE, 10-bin reliability) of (i) the raw
              vote fraction and (ii) an out-of-fold Platt-calibrated score (best_sota only via Platt, its merged
              score is not a probability)
B  site update for each held-out PI-CAI centre C with the Round-5 model-level LOCO items (detector, maps and
              database never saw C): add n = 0 / 10 / 25 / 50 / 100 / 200 labelled exams of C (their candidates and
              GT lesions, encoded with the FROZEN encoders - nothing refitted) to the database; test on the rest of C
              (patient neighbour-vote AUROC / AP from candidate kNN votes, k = 40, zone filter, prior fixed; lesion
              retrieval grade mAP); 20 random draws per n; wall time of the insert
C  hardware   on the fixed lesion benchmark (A1 + record): float vs binary; total vector length 256 .. 4096 bits
              (content and record halves); random bit flips 0-20% on stored vectors / queries / both; bytes / item,
              popcount words / query; exact-search time on 1e5 / 1e6 / 1e7 SYNTHETIC items (real store vectors
              replicated with 3% random flips)

  PYTHONPATH=scripts python scripts/hvdb_metrics.py A|B|C [--fold f]
"""
import argparse
import csv
import json
import os
import pickle
import sys
import time

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hvdb_eval as V  # noqa: E402
import hvdb_retr as RT  # noqa: E402
import hvdb_sim as S  # noqa: E402
from mri_hdc import hvdb as H  # noqa: E402

OUT = os.environ.get("HVDB_METRICS_OUT", "/data/hvdb/metrics")
FEAT = os.environ.get("HVDB_FEAT", "a1")
os.makedirs(OUT, exist_ok=True)


# ------------------------------------------------------------------ A: retrieval metrics
def ext_metrics(dist, cq, cd, valid, k=10):
    d = np.where(valid, dist, np.inf)
    order = np.argsort(d, axis=1, kind="stable")
    nv = valid.sum(1)
    cl = np.take_along_axis(np.broadcast_to(cd, d.shape), order, 1)
    live = np.arange(d.shape[1])[None, :] < nv[:, None]
    gain = np.where(live, np.clip(2 - np.abs(cl - cq[:, None]), 0, None), 0).astype(float)
    disc = 1 / np.log2(np.arange(2, d.shape[1] + 2))
    dcg = (gain[:, :k] * disc[:k]).sum(1)
    ideal = -np.sort(-np.where(valid, np.clip(2 - np.abs(cd[None, :] - cq[:, None]), 0, None), 0), 1)[:, :k]
    ndcg = dcg / np.maximum((ideal * disc[:k]).sum(1), 1e-9)
    same = (cl == cq[:, None]) & live
    first = np.where(same.any(1), same.argmax(1) + 1, np.inf)
    tot = same.sum(1)
    rel_n = (valid & (cd[None, :] == cq[:, None])).sum(1).astype(float)
    chance = {}
    for j in (1, 5, 10):  # probability that j random valid database items include >= 1 same-class item
        miss = np.ones(len(cq))
        for t in range(j):
            miss *= np.clip((nv - rel_n - t) / np.maximum(nv - t, 1), 0, 1)
        chance[f"chance_hit@{j}"] = 1 - miss
    out = {"ndcg10": ndcg, "mrr": 1 / first, **chance, **{f"hit@{j}": same[:, :j].any(1).astype(float) for j in (1, 5, 10)},
           **{f"recall@{j}": same[:, :j].sum(1) / np.maximum(tot, 1) for j in (10, 50, 100)}}
    return out


def partA_retrieval(a):
    per = {}
    for f in range(5):
        meta, F, cls, ef, A, Rn, reg = RT.prepare(f, FEAT)
        dbm = F.db & np.isin(F.kind, ["gt", "cand"])
        fit = np.where(dbm)[0]
        qi = np.where((F.role == "query") & (F.kind == "gt"))[0]
        di = fit
        valid = F.patient[qi][:, None] != F.patient[di][None, :]
        xc = valid & (F.centre[qi][:, None] != F.centre[di][None, :])
        for name, prm in (("record", {"base": "rec"}), ("a1", {"base": "a1"}), ("a1+record", {"w": 0.5}),
                          ("resnet+record", {"base": "resnet+rec"}), ("a1+record+QE10", {"w": 0.5, "qe": 10})):
            d, *_ = RT.lesion_dists(F, A, Rn, fit, qi, di, None, prm)
            for tag, v in (("all", valid), ("other_centre", xc)):
                m = ext_metrics(d, cls[qi], cls[di], v)
                for k_, x in m.items():
                    per.setdefault(name, {}).setdefault(f"{tag}:{k_}", []).append(x)
            per[name].setdefault("pid", []).append(F.patient[qi])
        print(f"A retrieval fold {f} done", flush=True)
    out = {}
    for name, d in per.items():
        g = np.concatenate(d["pid"])
        out[name] = {k: H.bootstrap(g, (lambda arr: lambda i: np.nanmean(np.where(np.isinf(arr[i]), np.nan, arr[i])))(np.concatenate(v)), n=1000)
                     for k, v in d.items() if k != "pid"}
    json.dump(out, open(f"{OUT}/A_retrieval.json", "w"), indent=1, default=float)
    pickle.dump({n: {k: np.concatenate(v) for k, v in d.items()} for n, d in per.items()},
                open(f"{OUT}/A_retrieval_perquery.pkl", "wb"))  # per-query arrays for paired comparisons
    return out


def platt_oof(s, y, fold):
    from sklearn.linear_model import LogisticRegression
    p = np.zeros(len(s))
    for f in np.unique(fold):
        tr = fold != f
        m = LogisticRegression(C=1e6, max_iter=1000).fit(s[tr, None], y[tr])
        p[fold == f] = m.predict_proba(s[fold == f, None])[:, 1]
    return p


def op_points(s, y, fold, sens=(0.90, 0.95)):
    out = {}
    for t in sens:
        tp = fp = tn = fn = 0
        for f in np.unique(fold):
            tr, te = fold != f, fold == f
            pos = np.sort(s[tr][y[tr] == 1])
            thr = pos[int(np.floor((1 - t) * len(pos)))]  # threshold keeping >= t sensitivity on the other folds
            pr = s[te] >= thr
            tp += int((pr & (y[te] == 1)).sum()); fn += int((~pr & (y[te] == 1)).sum())
            fp += int((pr & (y[te] == 0)).sum()); tn += int((~pr & (y[te] == 0)).sum())
        n = tp + fp + tn + fn
        out[f"sens{int(t * 100)}"] = {"sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp), "ppv": tp / max(tp + fp, 1),
                                      "npv": tn / max(tn + fn, 1), "biopsies_avoided_pct": 100 * (tn + fn) / n,
                                      "missed_cspca_pct_of_cspca": 100 * fn / (tp + fn)}
    return out


def calib(p, y, bins=10):
    e = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, e) - 1, 0, bins - 1)
    rel = []
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            rel.append([float(e[b]), float(e[b + 1]), int(m.sum()), float(p[m].mean()), float(y[m].mean())])
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return {"brier": float(np.mean((p - y) ** 2)), "ece": float(ece), "reliability": rel}


def net_benefit(p, y, ts=(0.05, 0.10, 0.20, 0.30)):
    n = len(y)
    out = {}
    for t in ts:
        pr = p >= t
        tp, fp = (pr & (y == 1)).sum(), (pr & (y == 0)).sum()
        out[str(t)] = {"model": float(tp / n - fp / n * t / (1 - t)), "biopsy_all": float(y.mean() - (1 - y.mean()) * t / (1 - t))}
    return out


def partA_scoring(a):
    meta = pickle.load(open(f"{S.ITEMS}/fixed.pkl", "rb"))["exams"]
    K = pickle.load(open("/data/sota/base/cv_clean_hknnw_cases.pkl", "rb"))
    bs = {}
    for f in range(5):
        bs.update(K[("merged", f)]["case_pred"])
    runs = {}
    for name, p in (("vote_record", "/data/hvdb/eval4/patient_vote_record_D2048_k1.pkl"),
                    ("vote_A1+record", "/data/hvdb/eval4/patient_vote_content_A1+record_D2048_k1.pkl")):
        d = pickle.load(open(p, "rb"))
        runs[name] = dict(zip(d["study"].tolist(), d["vote"].tolist()))
    ids = sorted(set(bs) & set(runs["vote_record"]))
    y = np.array([meta[s]["cspca"] for s in ids])
    fold = np.array([meta[s]["efold"] for s in ids])
    pid = np.array([meta[s]["patient"] for s in ids])
    out = {"n": len(ids), "prevalence": float(y.mean())}
    for name, sc in (("best_sota", bs), *runs.items()):
        s = np.array([sc[i] for i in ids], float)
        o = {"auroc": H.bootstrap(pid, lambda i: roc_auc_score(y[i], s[i])),
             "ap": H.bootstrap(pid, lambda i: average_precision_score(y[i], s[i])), **op_points(s, y, fold)}
        pp = platt_oof(s, y, fold)
        o["platt"] = {"calibration": calib(pp, y), "net_benefit": net_benefit(pp, y)}
        if name.startswith("vote"):
            o["raw_fraction"] = {"calibration": calib(s, y), "net_benefit": net_benefit(s, y)}
        out[name] = o
        print(name, round(o["auroc"][0], 3), round(o["ap"][0], 3), o["sens90"], flush=True)
    json.dump(out, open(f"{OUT}/A_scoring.json", "w"), indent=1, default=float)


# ------------------------------------------------------------------ B: site update
def partB(a):
    meta = pickle.load(open(f"{S.ITEMS}/fixed.pkl", "rb"))
    ex = meta["exams"]
    rng = np.random.default_rng(0)
    out = {}
    for c in ("PCNN", "RUMC", "ZGT"):
        F = V.Fold(c, pickle.load(open(f"{S.ITEMS}/loco_{c}.pkl", "rb")), meta, S.FIELDS)
        A = np.load(f"{S.ITEMS}/nnunetL_fold{c}.npy")
        cls = S.ordinal(F, meta)
        dbr = F.db & np.isin(F.kind, ["gt", "cand"])
        ce = H.ContentEncoder(A.shape[1], 2048).fit(A[F.db])  # frozen: fitted once on the original database
        re = H.record_encoder(2048, S.FIELDS, [F.feats[i] for i in np.where(F.dbc)[0]])
        P = np.concatenate([H.pack(ce.encode(A)), H.pack(H.encode_record(re, F.feats))], 1)
        prior = float(F.tp[F.dbc].mean())
        q_items = (F.role == "query") & np.isin(F.kind, ["gt", "cand"])
        studies = np.array(sorted(set(F.study[F.role == "query"])))
        res = {}
        for n in (0, 10, 25, 50, 100, 200):
            rows = []
            for rep in range(20 if n else 1):
                add = set(rng.choice(studies, n, replace=False).tolist()) if n else set()
                t0 = time.perf_counter()
                add_idx = np.where(q_items & np.isin(F.study, list(add)))[0]
                db_idx = np.concatenate([np.where(dbr)[0], add_idx])  # inserting = appending the already-encoded items
                t_add = (time.perf_counter() - t0) * 1000
                dbc = db_idx[F.kind[db_idx] == "cand"]
                test = [s for s in studies if s not in add]
                qc = np.where((F.role == "query") & (F.kind == "cand") & np.isin(F.study, test))[0]
                sc = V.knn_scores(V.dist_hv(P, qc, dbc), F.tp[dbc].astype(float), F.zone[qc], F.zone[dbc], 40, prior)
                pm = {}
                for i, v in zip(qc, sc):
                    pm[F.study[i]] = max(pm.get(F.study[i], 0.0), v)
                y = np.array([ex[s]["cspca"] for s in test])
                s_ = np.array([pm.get(s, 0.0) for s in test])
                qg = np.where((F.role == "query") & (F.kind == "gt") & np.isin(F.study, test))[0]
                dist = V.dist_hv(P, qg, db_idx)
                valid = F.patient[qg][:, None] != F.patient[db_idx][None, :]
                _, ap, _ = RT.metrics(dist, cls[qg][:, None] == cls[db_idx][None, :], valid)
                rows.append([roc_auc_score(y, s_), average_precision_score(y, s_), float(np.nanmean(ap)), t_add])
            r = np.array(rows)
            res[n] = {"auroc": [float(r[:, 0].mean()), *np.percentile(r[:, 0], [2.5, 97.5]).tolist()],
                      "ap": [float(r[:, 1].mean()), *np.percentile(r[:, 1], [2.5, 97.5]).tolist()],
                      "lesion_grade_mAP": [float(r[:, 2].mean()), *np.percentile(r[:, 2], [2.5, 97.5]).tolist()],
                      "insert_ms": float(r[:, 3].mean()), "draws": len(r), "n_test_exams": len(studies) - n}
            print(c, n, {k: (round(v[0], 3) if isinstance(v, list) else v) for k, v in res[n].items()}, flush=True)
        out[c] = res
    # references: frozen best_sota LOCO and the in-distribution CV score on the same centre (all exams of C)
    lo = json.load(open("/data/sota/base/loco_native_best_sota.json"))
    K = pickle.load(open("/data/sota/base/cv_clean_hknnw_cases.pkl", "rb"))
    cv = {}
    for f in range(5):
        cv.update(K[("merged", f)]["case_pred"])
    cvio = {}
    for f in range(5):
        cvio.update(K[("image_only", f)]["case_pred"])
    for c in out:
        st = [s for s in cv if ex[s]["centre"] == c]
        y = np.array([ex[s]["cspca"] for s in st])
        out[c]["ref"] = {"best_sota_loco_auroc": [r["native"]["patient_auroc"] for r in lo["per_fold"] if r["fold"] == c][0],
                         "best_sota_cv_auroc_this_centre": float(roc_auc_score(y, [cv[s] for s in st])),
                         "best_sota_cv_image_only_auroc_this_centre": float(roc_auc_score(y, [cvio[s] for s in st]))}
    json.dump(out, open(f"{OUT}/B_site_update.json", "w"), indent=1, default=float)


# ------------------------------------------------------------------ C: hardware-facing curves
def flip(P, p, rng):
    if p == 0:
        return P
    b = np.unpackbits(P.view(np.uint8), axis=1)
    b ^= (rng.random(b.shape) < p).astype(np.uint8)
    return np.packbits(b, axis=1).view(np.uint64)


def partC(a):
    rng = np.random.default_rng(0)
    out = {"length": {}, "flips": {}, "float": {}, "scale_synthetic": {}}
    acc = {}
    for f in range(5):
        meta, F, cls, ef, A, Rn, reg = RT.prepare(f, FEAT)
        fit = np.where(F.db & np.isin(F.kind, ["gt", "cand"]))[0]
        qi = np.where((F.role == "query") & (F.kind == "gt"))[0]
        di = fit
        valid = F.patient[qi][:, None] != F.patient[di][None, :]
        rel = cls[qi][:, None] == cls[di][None, :]
        for L in (256, 512, 1024, 2048, 4096):
            Pa, Za = RT.simhash(A[fit], A, L // 2)
            re = H.record_encoder(L // 2, S.FIELDS, [F.feats[i] for i in fit if F.kind[i] == "cand"])
            P = np.concatenate([Pa, H.pack(H.encode_record(re, F.feats))], 1)
            _, ap, _ = RT.metrics(RT.ham(P[qi], P[di]), rel, valid)
            acc.setdefault(f"len{L}", []).append(ap)
            if L == 4096:
                zf = np.concatenate([Za / (np.linalg.norm(Za, axis=1, keepdims=True) + 1e-9),
                                     F.rec_float / (np.linalg.norm(F.rec_float, axis=1, keepdims=True) + 1e-9)], 1)
                _, ap, _ = RT.metrics(RT.cos_dist(zf[qi], zf[di]), rel, valid)
                acc.setdefault("float", []).append(ap)
            if L == 2048:
                for p in (0.01, 0.02, 0.05, 0.10, 0.20):
                    for where in ("stored", "query", "both"):
                        Ps = flip(P[di], p, rng) if where in ("stored", "both") else P[di]
                        Pq = flip(P[qi], p, rng) if where in ("query", "both") else P[qi]
                        _, ap, _ = RT.metrics(RT.ham(Pq, Ps), rel, valid)
                        acc.setdefault(f"flip{p}_{where}", []).append(ap)
        acc.setdefault("pid", []).append(F.patient[qi])
        print(f"C fold {f} done", flush=True)
    g = np.concatenate(acc.pop("pid"))
    for k, v in acc.items():
        arr = np.concatenate(v)
        val = H.bootstrap(g, lambda i: np.nanmean(arr[i]), n=500)
        if k.startswith("len"):
            L = int(k[3:])
            out["length"][L] = {"grade_mAP": val, "bytes_per_item": L // 8, "popcount_words_per_comparison": L // 64}
        elif k == "float":
            out["float"] = {"grade_mAP": val, "note": "float cosine on the same standardised features; bytes/item float32 = 4 x (256 + record fields)"}
        else:
            p, where = k[4:].split("_")
            out["flips"].setdefault(where, {})[p] = val
    store = np.load("/data/hvdb/store/v1/patches/bits_content.npy")
    for N in (100_000, 1_000_000, 10_000_000):
        X = np.empty((N, store.shape[1]), np.uint8)
        for s in range(0, N, 500_000):
            n = min(500_000, N - s)
            X[s:s + n] = store[rng.integers(0, len(store), n)] ^ np.packbits(rng.random((n, store.shape[1] * 8)) < 0.03, axis=1)
        Xv = X.view(np.uint64)
        ts = []
        for i in rng.integers(0, N, 20):
            t0 = time.perf_counter()
            d = np.bitwise_count(Xv ^ Xv[i]).sum(1)
            np.argpartition(d, 10)[:10]
            ts.append((time.perf_counter() - t0) * 1000)
        out["scale_synthetic"][N] = {"memory_MB": X.nbytes / 1e6, "exact_query_ms_median": float(np.median(ts)),
                                     "popcount_words_per_query": int(N * Xv.shape[1])}
        print("scale", N, out["scale_synthetic"][N], flush=True)
        del X, Xv
    json.dump(out, open(f"{OUT}/C_hardware.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != "scale_synthetic"}, default=lambda x: round(float(x), 3))[:2000])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["A", "B", "C"])
    a = ap.parse_args()
    if a.part == "A":
        if FEAT == "a1":
            partA_scoring(a)
        partA_retrieval(a)
    elif a.part == "B":
        partB(a)
    else:
        partC(a)
