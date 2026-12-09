#!/usr/bin/env python3
"""Persistent hypervector database (store v1), step 2: frozen front-end features for every planned job (nnU-Net env).

Front end v1 (frozen, versioned): the csPCa nnU-Net detector Dataset503 split fold0 (trained on PI-CAI folds 1-4;
checkpoint_final), decoder stage 3 (128 channels, 3 x 2 x 2 mm), tiles of the plan's patch size averaged, no
mirroring; CPU inference (bfloat16 autocast). Every crop pixel of the job is mapped once to a feature cell on the
nnU-Net grid (crop box + kept slices -> native T2W -> preprocessing bbox / resampling), then every item is pooled the
same way: pixel-weighted mean over its cells + max over the cells of its core (regions: 1 px in-plane erosion;
patches and gland: the whole item) -> 256 floats (float16 on disk).
Output: <store>/feat_<source>_<shard>.pkl = [{exam, study, regions: (n, 256), gland: (256,), patches: (m, 256)}].

  /data/sota/envs/nnunet/bin/python scripts/hvdb_store_features.py --source picai --shard 0 --nshard 4
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hvdb_nnunet_features as NF  # noqa: E402

STORE = "/data/hvdb/store"
FRONT_END = {"name": "nnunet503_fold0_dec3", "dataset": "Dataset503_PicaiLesionsNested", "split": 0,
             "trainer": "nnUNetTrainerCELoss_250epochs", "checkpoint": "checkpoint_final.pth", "layer": "decoder.stages[3]",
             "pool": "mean + core max", "dims": 256}
FRONT_END_V2 = {"name": "nnunet505_fold0_dec3", "dataset": "Dataset505_PicaiLesionsUp", "split": 0,
                "trainer": "nnUNetTrainerFocalCE_1000epochs", "checkpoint": "checkpoint_final.pth",
                "layer": "decoder.stages[3]", "pool": "mean + core max", "dims": 256}
RES_V2 = "/data/auroc/up/nnunet/results/Dataset505_PicaiLesionsUp/nnUNetTrainerFocalCE_1000epochs__nnUNetPlans__3d_fullres"


def cell_map(shape, box, props, stride, fshape):
    """(Z, 96, 96) crop pixel -> flat feature-cell index on the preprocessed grid."""
    Z, S, _ = shape
    y0, y1, x0, x1 = box["box"]
    lo = [b[0] for b in props["bbox_used_for_cropping"]]
    sc = np.array(props["shape_after_cropping_and_before_resampling"], float)
    pre = np.array(props["shape_after_resampling"], float)
    j, yy, xx = np.meshgrid(np.arange(Z), np.arange(S), np.arange(S), indexing="ij")
    z = np.array(box["kept"])[j]
    ny = y0 + (yy + 0.5) * (y1 - y0) / S - 0.5
    nx = x0 + (xx + 0.5) * (x1 - x0) / S - 0.5
    c = np.stack([z - lo[0], ny - lo[1], nx - lo[2]], -1).astype(float)
    q = np.floor(((c + 0.5) * pre / sc - 0.5) / np.array(stride)).astype(int)
    q = np.clip(q, 0, np.array(fshape) - 1)
    return np.ravel_multi_index(q.reshape(-1, 3).T, fshape).reshape(shape)


def pool(Ff, cm_flat, idx, core_idx):
    w = np.bincount(cm_flat[idx])
    u = np.nonzero(w)[0]
    mean = Ff[:, u] @ w[u] / w.sum()
    mx = Ff[:, np.unique(cm_flat[core_idx])].max(1)
    return np.concatenate([mean, mx]).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--front-end", default="v1", choices=["v1", "v2"],
                    help="v2: the 1,000-epoch focal+CE detector (Dataset505 fold 0, same plans); features go to <store>/v2_feat")
    a = ap.parse_args()
    global FRONT_END
    res, out_dir = NF.RES, STORE
    if a.front_end == "v2":
        FRONT_END, res, out_dir = FRONT_END_V2, RES_V2, f"{STORE}/v2_feat"
        os.makedirs(out_dir, exist_ok=True)
    import torch
    import nnunetv2.inference.predict_from_raw_data as PR
    from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
    from nnunetv2.training.nnUNetTrainer.variants.loss.nnUNetTrainerCELoss import nnUNetTrainerCELoss
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    import blosc2
    torch.set_num_threads(a.threads)
    _f = PR.recursive_find_trainer_class_by_name
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    PR.recursive_find_trainer_class_by_name = lambda n, *x: nnUNetTrainerCELoss if n == "nnUNetTrainerCELoss_250epochs" \
        else nnUNetTrainer if n == "nnUNetTrainerFocalCE_1000epochs" else _f(n, *x)  # inference only: same network
    plans = json.load(open(os.path.join(NF.PRE, "nnUNetPlans.json")))
    c3 = plans["configurations"]["3d_fullres"]
    patch, strides = c3["patch_size"], c3["architecture"]["arch_kwargs"]["strides"]
    stride = tuple(int(np.prod([s[ax] for s in strides[:3]])) for ax in range(3))
    C = c3["architecture"]["arch_kwargs"]["features_per_stage"][2]
    pm, dj = PlansManager(plans), json.load(open(os.path.join(NF.PRE, "dataset.json")))
    cm_ = pm.get_configuration("3d_fullres")
    pre = DefaultPreprocessor(verbose=False)
    p = PR.nnUNetPredictor(use_mirroring=False, device=torch.device("cpu"), verbose=False)
    p.initialize_from_trained_model_folder(res, use_folds=(FRONT_END["split"],), checkpoint_name=FRONT_END["checkpoint"])
    net = p.network.eval()
    jobs = pickle.load(open(f"{STORE}/jobs_{a.source}.pkl", "rb"))[a.shard::a.nshard]
    if a.limit:
        jobs = jobs[:a.limit]
    op = f"{out_dir}/feat_{a.source}_{a.shard}.pkl"
    done = pickle.load(open(op, "rb")) if os.path.exists(op) else []
    seen = {r["exam"] for r in done}
    t0 = time.time()
    for n, jb in enumerate(jobs):
        if jb["exam"] in seen:
            continue
        if "b2nd" in jb["input"]:
            x = np.asarray(blosc2.open(jb["input"]["b2nd"] + ".b2nd")[:], np.float32)
            props = pickle.load(open(jb["input"]["b2nd"] + ".pkl", "rb"))
        else:
            x, _, props = pre.run_case(jb["input"]["nii"], None, pm, cm_, dj)
            x = x.astype(np.float32)
        props["shape_after_resampling"] = x.shape[1:]
        F = NF.features(net, x, patch, stride, C, torch, device="cpu")
        fs = F.shape[1:]
        Ff = F.reshape(C, -1)
        cm = cell_map(jb["shape"], jb["box"], props, stride, fs).ravel()
        reg = []
        for r in jb["regions"]:
            K = np.zeros(int(np.prod(jb["shape"])), bool)
            K[r["mask"]] = True
            core = ndimage.binary_erosion(K.reshape(jb["shape"]), np.ones((1, 3, 3), bool)).ravel()
            reg.append(pool(Ff, cm, r["mask"], np.flatnonzero(core) if core.any() else r["mask"]))
        patches = np.stack([pool(Ff, cm, pt[-1], pt[-1]) for pt in jb["patches"]]) if jb["patches"] else np.zeros((0, 2 * C), np.float16)
        done.append({"exam": jb["exam"], "study": jb["study"], "regions": np.array(reg, np.float16).reshape(-1, 2 * C),
                     "gland": pool(Ff, cm, jb["gland"], jb["gland"]), "patches": patches})
        if n % 10 == 0 or n == len(jobs) - 1:
            pickle.dump(done, open(op + ".tmp", "wb"), protocol=4)
            os.replace(op + ".tmp", op)
            print(f"{n + 1}/{len(jobs)} {jb['exam']}: {len(reg)} regions, {len(patches)} patches, "
                  f"{(time.time() - t0) / (n + 1):.1f} s/exam", flush=True)
    pickle.dump(done, open(op + ".tmp", "wb"), protocol=4)
    os.replace(op + ".tmp", op)
    json.dump(FRONT_END, open(f"{out_dir}/front_end.json", "w"), indent=1)


if __name__ == "__main__":
    main()
