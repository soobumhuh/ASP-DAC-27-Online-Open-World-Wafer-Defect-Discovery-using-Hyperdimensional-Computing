#!/usr/bin/env python3
"""Patch -> patch retrieval benchmark (detection-free grid patches, label-free ResNet features), out-of-fold.

Patches = store v1's 12 x 12 px gland grid (hvdb_store_plan.py jobs_picai.pkl). Descriptor = frozen ResNet-18
per-channel layer-2 features of the 28 x 28 cells the patch covers: per channel mean + max -> 768 floats.
Outer fold f: queries = fold f's lesion patches (lesion fraction >= 0.5, all of them); database = every patch of the
other folds; encoders (standardisation / PCA whitening / projection) fitted on the database patches. Metrics: share
of lesion patches (lesion fraction > 0) among the 10 nearest database patches of other patients (p@10), same-centre
share; base rate = lesion share of the database. Levers: PCA whitening (f), query expansion (e, k = 5). D = 2048.
Inner selection is not needed for these two fixed variants (no tuned parameter); both are reported.

  PYTHONPATH=scripts python scripts/hvdb_retr_patch.py
"""
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mri_hdc import hvdb as H  # noqa: E402
import hvdb_retr as RT  # noqa: E402

OUT = "/data/hvdb/retr"


def features():
    p = f"{OUT}/patch_resnet.npz"
    if os.path.exists(p):
        return dict(np.load(p, allow_pickle=True))
    FP = np.load("/data/hvdb/fe/resnet_l2_perchan.npy", mmap_mode="r")
    jobs = pickle.load(open("/data/hvdb/store/jobs_picai.pkl", "rb"))
    meta = pickle.load(open("/data/hvdb/items/fixed.pkl", "rb"))["exams"]
    d = np.load("/data/picai_all_masks.npz", mmap_mode="r")
    sid = np.asarray(d["study_id"])
    rows = {}
    for i in np.lexsort((np.asarray(d["slice_z"]), sid)):
        rows.setdefault(int(sid[i]), []).append(int(i))
    X, lf, st, pid, cen, ef = [], [], [], [], [], []
    t0 = time.time()
    for n, j in enumerate(jobs):
        r = rows[j["study"]]
        e = meta[j["study"]]
        cache = {}
        for (jj, rr, cc, gfr, pz, tz, les, _) in j["patches"]:
            if jj not in cache:
                cache[jj] = np.asarray(FP[r[jj]], dtype=np.float32).reshape(3, 128, 28, 28)
            y0, y1 = int(rr * 12 * 28 / 96), int(np.ceil((rr + 1) * 12 * 28 / 96))
            x0, x1 = int(cc * 12 * 28 / 96), int(np.ceil((cc + 1) * 12 * 28 / 96))
            blk = cache[jj][:, :, y0:y1, x0:x1].reshape(3, 128, -1)
            X.append(np.concatenate([blk.mean(-1).ravel(), blk.max(-1).ravel()]).astype(np.float16))
            lf.append(les), st.append(j["study"]), pid.append(e["patient"]), cen.append(e["centre"]), ef.append(e["efold"])
        if n % 300 == 0:
            print(f"{n}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    out = {"X": np.stack(X), "lf": np.array(lf, np.float32), "study": np.array(st), "pid": np.array(pid),
           "centre": np.array(cen), "efold": np.array(ef)}
    np.savez(p, **out)
    return out


def main():
    P = features()
    X, lf, pid, cen, ef = P["X"].astype(np.float32), P["lf"], P["pid"], P["centre"], P["efold"]
    res = {}
    per = {k: {"p10": [], "same": [], "pid": [], "base": []} for k in ("simhash", "pca", "pca+qe5")}
    for f in range(5):
        db = np.where(ef != f)[0]
        q = np.where((ef == f) & (lf >= 0.5))[0]
        for name in per:
            Pb, _ = RT.simhash(X[db], X, RT.D, pca=name != "simhash")
            idx = H.HammingIndex(Pb[db])
            for a in range(0, len(q), 256):
                qq = q[a:a + 256]
                dist = idx.dist(Pb[qq]).astype(float)
                dist[pid[qq][:, None] == pid[db][None, :]] = np.inf
                if name.endswith("qe5"):
                    nn = np.argpartition(dist, 5, axis=1)[:, :5]
                    bits = np.unpackbits(Pb.view(np.uint8), axis=1)
                    q2 = ((bits[qq] + bits[db[nn]].sum(1)) * 2 > 6).astype(np.uint8)
                    dist = idx.dist(H.pack(q2)).astype(float)
                    dist[pid[qq][:, None] == pid[db][None, :]] = np.inf
                top = np.argpartition(dist, 10, axis=1)[:, :10]
                per[name]["p10"].append((lf[db][top] > 0).mean(1))
                per[name]["same"].append((cen[db][top] == cen[qq][:, None]).mean(1))
                per[name]["pid"].append(pid[qq])
            per[name]["base"].append(float((lf[db] > 0).mean()))
        print(f"fold {f} done", flush=True)
    for name, d in per.items():
        g, p10, same = np.concatenate(d["pid"]), np.concatenate(d["p10"]), np.concatenate(d["same"])
        res[name] = {"lesion_patch_p@10": H.bootstrap(g, lambda i: np.mean(p10[i])), "same_centre@10": H.bootstrap(g, lambda i: np.mean(same[i])),
                     "base_rate": float(np.mean(d["base"])), "n_queries": int(len(g))}
        res[name]["_p10"] = p10
    g = np.concatenate(per["simhash"]["pid"])
    for name in ("pca", "pca+qe5"):
        a, b = res[name].pop("_p10"), res["simhash"]["_p10"]
        res[name]["delta_vs_simhash"] = H.bootstrap(g, lambda i: np.mean(a[i]) - np.mean(b[i]))
    res["simhash"].pop("_p10")
    json.dump(res, open(f"{OUT}/patch_benchmark.json", "w"), indent=1, default=float)
    print(json.dumps(res, default=lambda x: round(float(x), 3)))


if __name__ == "__main__":
    main()
