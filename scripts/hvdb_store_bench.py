#!/usr/bin/env python3
"""Persistent hypervector database (store v1), step 4: Qdrant mirror, benchmarks, retrieval sanity, API demo.

  sizes     bytes per item on disk (packed bits per block, payload), totals
  exact     numpy popcount search latency per table (single query; with / without payload filter)
  scale     synthetic items (real PI-CAI patch HVs replicated with 3% random bit flips - stated as synthetic) at
            1e5 and 1e6: numpy exact latency and memory; Qdrant at 1e5 (temporary collection, deleted after)
  qdrant    permanent collections sohuh_hvdb_v1_{regions,patients,patches} (gRPC upload); recall@10 vs the exact
            numpy search (tie-aware) and latency for HNSW + binary quantization, and exact mode
  sanity    retrieval quality inside the store (encoders fitted on all PI-CAI: in-sample, label-free) next to the
            out-of-fold references; ingest check: Prostate158 / Liss patients searched against PI-CAI patients
  api       query by example, filters, update and delete on an in-memory copy (the store on disk is not changed)
Writes <store>/bench.json.

  PYTHONPATH=/data/hvdb/pylib python scripts/hvdb_store_bench.py --store /data/hvdb/store/v1
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mri_hdc.hvdb_store import HVStore  # noqa: E402


def dir_size(p):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs)


def popcount_search(X, q, k=10):
    d = np.bitwise_count(X.view(np.uint64) ^ q.view(np.uint64)).sum(1)
    return np.argpartition(d, k)[:k], d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="/data/hvdb/store/v1")
    ap.add_argument("--url", default="172.17.0.1")
    ap.add_argument("--nq", type=int, default=200)
    ap.add_argument("--skip-qdrant", action="store_true")
    ap.add_argument("--prefix", default="sohuh_hvdb_v1_", help="Qdrant collection prefix (v2: sohuh_hvdb_v2_)")
    a = ap.parse_args()
    st = HVStore(a.store)
    R, Pa, Pt = st.tables["regions"], st.tables["patches"], st.tables["patients"]
    rng = np.random.default_rng(0)
    out = {"counts": {n: len(t) for n, t in st.tables.items()}}
    # ---------------- sizes
    out["sizes"] = {n: {"disk_bytes": dir_size(t.path), "bits_bytes_per_item_per_block": t.W,
                        "blocks": t.blocks, "disk_bytes_per_item": dir_size(t.path) / max(1, len(t.meta["id"]))}
                    for n, t in st.tables.items()}
    out["sizes"]["total_disk_bytes"] = dir_size(a.store)
    print("sizes", json.dumps(out["sizes"], default=float)[:600], flush=True)
    # ---------------- exact latency
    lat = {}
    for n, t, blk, flt in (("regions", R, ["content", "record"], {"source": "picai"}), ("patches", Pa, ["content"], {"source": "picai"}),
                           ("patients", Pt, ["img", "img_record", "clin"], {"source": "picai"})):
        qi = rng.choice(np.where(t.meta["alive"])[0], min(a.nq, len(t)), replace=False)
        for tag, f in (("no_filter", None), ("filter", flt)):
            ts = []
            for i in qi[:100]:
                q = {b: t.bits[b][i] for b in blk if t.has[b][i]}
                t0 = time.perf_counter()
                t.search(q, 10, f)
                ts.append((time.perf_counter() - t0) * 1000)
            lat[f"{n}/{tag}"] = {"median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)), "n_items": len(t)}
    out["exact_latency"] = lat
    print("exact", json.dumps(lat), flush=True)
    # ---------------- synthetic scale (numpy)
    base = Pa.bits["content"][Pa.meta["alive"]]
    scale = {}
    for N in (100_000, 1_000_000):
        reps = int(np.ceil(N / len(base)))
        X = np.tile(base, (reps, 1))[:N].copy()
        flips = rng.random((N, X.shape[1] * 8)) < 0.03 if N <= 100_000 else None
        if flips is not None:
            X ^= np.packbits(flips, axis=1)
        else:  # 1e6: flip bits block-wise to bound memory
            for s in range(0, N, 100_000):
                X[s:s + 100_000] ^= np.packbits(rng.random((min(100_000, N - s), X.shape[1] * 8)) < 0.03, axis=1)
        ts = []
        for i in rng.choice(N, 50, replace=False):
            t0 = time.perf_counter()
            popcount_search(X, X[i])
            ts.append((time.perf_counter() - t0) * 1000)
        scale[str(N)] = {"memory_MB": X.nbytes / 1e6, "numpy_exact_median_ms": float(np.median(ts)),
                         "numpy_exact_p95_ms": float(np.percentile(ts, 95))}
        print("scale", N, scale[str(N)], flush=True)
        if N == 100_000:
            X1e5 = X
    out["scale_numpy"] = scale
    # ---------------- sanity (in-sample encoders, label-free)
    san = {}
    m = R.meta
    pic = m["source"] == "picai"
    gt = np.where(pic & (m["kind"] == "gt") & m["alive"])[0]
    p10 = []
    for i in gt:
        res = R.search({"content": R.bits["content"][i], "record": R.bits["record"][i]}, 10,
                       {"source": "picai", "patient": ("!=", m["patient"][i])})
        p10.append(np.mean([bool(m["region_cspca"][j]) for j, _ in res]))
    san["regions_gt_query_p@10_cspca"] = float(np.mean(p10))
    san["regions_base_rate_cspca"] = float(np.mean([bool(x) for x in m["region_cspca"][pic]]))
    pm = Pa.meta
    lq = np.where((pm["source"] == "picai") & (np.array([x or 0 for x in pm["lesion_frac"]], float) >= 0.5))[0]
    lq = rng.choice(lq, min(1000, len(lq)), replace=False)
    hit, same_c = [], []
    lf = np.array([x if x is not None else 0 for x in pm["lesion_frac"]], float)
    for i in lq:
        res = Pa.search({"content": Pa.bits["content"][i]}, 10, {"source": "picai", "patient": ("!=", pm["patient"][i])})
        hit.append(np.mean([lf[j] > 0 for j, _ in res]))
        same_c.append(np.mean([pm["centre"][j] == pm["centre"][i] for j, _ in res]))
    san["patches_lesion_query_p@10_lesion"] = float(np.mean(hit))
    san["patches_base_rate_lesion"] = float(np.mean(lf[pm["source"] == "picai"] > 0))
    san["patches_same_centre@10"] = float(np.mean(same_c))
    tm = Pt.meta
    picp = np.where(tm["source"] == "picai")[0]
    y = np.array([int(x) for x in tm["case_cspca"][picp]])
    for name, blk in (("img+record+clin", ["img", "img_record", "clin"]), ("img+record", ["img", "img_record"]),
                      ("patient_bundle", ["patient"]), ("clin_only", ["clin"])):
        sc = []
        for i in picp:
            res = Pt.search({b: Pt.bits[b][i] for b in blk if Pt.has[b][i]}, 20,
                            {"source": "picai", "patient": ("!=", tm["patient"][i])})
            sc.append(np.mean([tm["case_cspca"][j] for j, _ in res]))
        san[f"patients_vote20_auroc_{name}"] = float(roc_auc_score(y, sc))
    ing = {}
    for src in ("p158", "liss"):
        qi = np.where((tm["source"] == src) & np.array([x is not None for x in tm["case_cspca"]]))[0]
        if not len(qi):
            continue
        yy = np.array([int(tm["case_cspca"][i]) for i in qi])
        sc = [np.mean([tm["case_cspca"][j] for j, _ in Pt.search({b: Pt.bits[b][i] for b in ("img", "img_record") if Pt.has[b][i]},
                                                                  20, {"source": "picai"})]) for i in qi]
        ing[src] = {"n": int(len(qi)), "n_pos": int(yy.sum()), "vote20_auroc_img+record": float(roc_auc_score(yy, sc))}
    san["ingest_vs_picai"] = ing
    out["sanity"] = san
    print("sanity", json.dumps(san), flush=True)
    # ---------------- API demo on an in-memory copy
    i0 = int(gt[0])
    demo = {"query_id": R.meta["id"][i0],
            "top3": [(r["id"], d, r["kind"], r["zone"], r["region_isup"]) for r, d in st.query_by_id("regions", R.meta["id"][i0], 3, exclude_same="patient")]}
    n_before = len(R)
    R.update(R.meta["id"][i0], note="demo")
    deleted = R.delete([R.meta["id"][i0]])
    demo.update(deleted=deleted, alive_after_delete=len(R), alive_before=n_before)
    R.meta["alive"][i0] = True  # undo (not saved)
    R.meta["note"][i0] = None
    out["api_demo"] = demo
    # ---------------- Qdrant
    if not a.skip_qdrant:
        from qdrant_client import QdrantClient
        from qdrant_client import models as qm
        cl = QdrantClient(host=a.url, grpc_port=6334, prefer_grpc=True, check_compatibility=False, timeout=600)
        out["qdrant_upload"] = st.to_qdrant(cl, prefix=a.prefix)
        print("qdrant upload", out["qdrant_upload"], flush=True)
        qd = {}
        for n, t, blk in (("regions", R, "content"), ("patches", Pa, "content"), ("patients", Pt, "patient")):
            qi = rng.choice(np.where(t.meta["alive"])[0], min(a.nq, len(t)), replace=False)
            for mode in ("hnsw_bq", "hnsw_bq_rescore", "exact"):
                rec, ts = [], []
                for i in qi:
                    q = (np.unpackbits(t.bits[blk][i]).astype(np.float32) * 2 - 1).tolist()
                    sp = {"exact": qm.SearchParams(exact=True),
                          "hnsw_bq": qm.SearchParams(hnsw_ef=128, quantization=qm.QuantizationSearchParams(rescore=False)),
                          "hnsw_bq_rescore": qm.SearchParams(hnsw_ef=128, quantization=qm.QuantizationSearchParams(rescore=True, oversampling=2.0))}[mode]
                    t0 = time.perf_counter()
                    r = cl.query_points(f"{a.prefix}{n}", query=q, using=blk, limit=10, search_params=sp, with_payload=False)
                    ts.append((time.perf_counter() - t0) * 1000)
                    got = [p.id for p in r.points]
                    _, d = popcount_search(t.bits[blk][t.meta["alive"]], t.bits[blk][i])
                    alive_idx = np.where(t.meta["alive"])[0]
                    dmap = dict(zip(alive_idx.tolist(), d.tolist()))
                    kth = np.sort(d)[9]
                    rec.append(np.mean([dmap.get(g, 1e9) <= kth for g in got]))
                qd[f"{n}/{mode}"] = {"recall@10": float(np.mean(rec)), "median_ms": float(np.median(ts)),
                                     "p95_ms": float(np.percentile(ts, 95)), "n_points": len(t)}
                print("qdrant", n, mode, qd[f"{n}/{mode}"], flush=True)
        out["qdrant"] = qd
        # synthetic 1e5 (temporary)
        name = "sohuh_hvdb_bench_1e5"
        if cl.collection_exists(name):
            cl.delete_collection(name)
        cl.create_collection(name, vectors_config=qm.VectorParams(size=2048, distance=qm.Distance.DOT, datatype=qm.Datatype.FLOAT16, on_disk=True),
                             quantization_config=qm.BinaryQuantization(binary=qm.BinaryQuantizationConfig(always_ram=True)))
        t0 = time.time()
        for s in range(0, len(X1e5), 1000):
            V = (np.unpackbits(X1e5[s:s + 1000], axis=1).astype(np.float32) * 2 - 1).astype(np.float16)
            cl.upsert(name, points=qm.Batch(ids=list(range(s, s + len(V))), vectors=V.tolist()), wait=False)
        while cl.get_collection(name).status != qm.CollectionStatus.GREEN:
            time.sleep(5)
        up = time.time() - t0
        rec, ts = [], []
        for i in rng.choice(len(X1e5), 100, replace=False):
            q = (np.unpackbits(X1e5[i]).astype(np.float32) * 2 - 1).tolist()
            t0 = time.perf_counter()
            r = cl.query_points(name, query=q, limit=10, search_params=qm.SearchParams(hnsw_ef=128, quantization=qm.QuantizationSearchParams(rescore=True, oversampling=2.0)))
            ts.append((time.perf_counter() - t0) * 1000)
            _, d = popcount_search(X1e5, X1e5[i])
            kth = np.sort(d)[9]
            rec.append(np.mean([d[p.id] <= kth for p in r.points]))
        out["qdrant_scale_1e5_synthetic"] = {"upload_s": up, "recall@10": float(np.mean(rec)),
                                             "median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95))}
        print("qdrant 1e5", out["qdrant_scale_1e5_synthetic"], flush=True)
        cl.delete_collection(name)
    json.dump(out, open(os.path.join(a.store, "bench.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
