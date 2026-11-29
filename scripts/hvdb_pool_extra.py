#!/usr/bin/env python3
"""Hypervector database: content descriptors of every existing item from another frozen front end (CPU).

Reads the items of hvdb_build.py (crop-grid region masks) and pools a cached per-slice feature map (N, C, g, g),
rows = the slice file, inside each region exactly as the ResNet content: mean over the region's feature cells
(pixel-count weighted) + max over its core (1 px in-plane erosion) -> 2C floats; also the whole gland.
Front end B = ProFound stage 1 (mri_feature_cache/fe_profound_s1_all.npy, 96 channels on a 24 x 24 grid; the three
sequences enter the network together, so the descriptor is joint, not per channel).
Writes <items>/<name>_fold<f>.npy (aligned with fold<f>.pkl items) and <items>/<name>_gland.pkl.

  python scripts/hvdb_pool_extra.py --name profound --cache mri_feature_cache/fe_profound_s1_all.npy
"""
import argparse
import os
import pickle
from multiprocessing import get_context

import numpy as np
from scipy import ndimage

import _path  # noqa: F401

G = {}


def pool(rows, K):
    FM = G["fm"]
    C, h = FM.shape[1], FM.shape[-1]
    core = ndimage.binary_erosion(K, np.ones((1, 3, 3), bool))
    if not core.any():
        core = K
    S = K.shape[-1]
    acc, n, mx = np.zeros(C), 0.0, np.full(C, -np.inf)
    for j in np.where(K.any((1, 2)))[0]:
        ys, xs = np.nonzero(K[j])
        cell = ((ys + 0.5) * h / S).astype(int) * h + ((xs + 0.5) * h / S).astype(int)
        w = np.bincount(cell, minlength=h * h).astype(np.float64)
        u = np.nonzero(w)[0]
        f = np.asarray(FM[rows[j]], dtype=np.float32).reshape(C, h * h)
        acc += f[:, u] @ w[u]
        n += w.sum()
        if core[j].any():
            cy, cx = np.nonzero(core[j])
            cu = np.unique(((cy + 0.5) * h / S).astype(int) * h + ((cx + 0.5) * h / S).astype(int))
            mx = np.maximum(mx, f[:, cu].max(-1))
    return np.concatenate([acc / n, mx]).astype(np.float32)


def job(args):
    study, masks = args
    rows = G["idx"][study]
    shape = (len(rows), 96, 96)
    out = []
    for m in masks:
        K = np.zeros(int(np.prod(shape)), bool)
        K[m] = True
        out.append(pool(rows, K.reshape(shape)))
    return study, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="profound")
    ap.add_argument("--cache", default="mri_feature_cache/fe_profound_s1_all.npy")
    ap.add_argument("--slices", default="/data/picai_all_masks.npz")
    ap.add_argument("--items", default="/data/hvdb/items")
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    d = np.load(a.slices, mmap_mode="r")
    sid, z = np.asarray(d["study_id"]), np.asarray(d["slice_z"])
    idx = {}
    for i in np.lexsort((z, sid)):
        idx.setdefault(int(sid[i]), []).append(int(i))
    G.update(idx={k: np.array(v) for k, v in idx.items()}, fm=np.load(a.cache, mmap_mode="r"))
    gp = os.path.join(a.items, f"{a.name}_gland.pkl")
    if not os.path.exists(gp):
        gl = np.asarray(d["gland_mask"])
        work = [(s, [np.flatnonzero(gl[r] > 0)]) for s, r in G["idx"].items()]
        with get_context("fork").Pool(a.workers) as p:
            res = p.map(job, work, chunksize=8)
        pickle.dump({s: v[0] for s, v in res}, open(gp, "wb"))
        print("gland done", flush=True)
    for f in range(5):
        op = os.path.join(a.items, f"{a.name}_fold{f}.npy")
        if os.path.exists(op):
            continue
        items = pickle.load(open(os.path.join(a.items, f"fold{f}.pkl"), "rb"))["items"]
        by = {}
        for i, it in enumerate(items):
            by.setdefault(it["study"], []).append(i)
        work = [(s, [items[i]["mask"] for i in ii]) for s, ii in by.items()]
        with get_context("fork").Pool(a.workers) as p:
            res = p.map(job, work, chunksize=4)
        out = None
        for (s, vs) in res:
            for i, v in zip(by[s], vs):
                if out is None:
                    out = np.zeros((len(items), len(v)), np.float32)
                out[i] = v
        np.save(op, out)
        print(f"fold {f}: {out.shape}", flush=True)


if __name__ == "__main__":
    main()
