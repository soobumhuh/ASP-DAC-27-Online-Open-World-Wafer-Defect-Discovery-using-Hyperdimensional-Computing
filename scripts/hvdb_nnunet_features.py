#!/usr/bin/env python3
"""Hypervector database, front end A: region descriptors from the per-split csPCa nnU-Net detectors (GPU).

Dataset503 (branch mri-auroc) has 25 splits: fold<f> (trained without fold f) and nest<f><g> (trained without f and g);
the validation cases of a split are exactly its held-out fold. Strictly out-of-fold, mirroring the HVDB roles:
  outer fold f, role query  (fold f exams)            -> features of split fold<f>
  outer fold f, role db/val (an exam of fold g != f)  -> features of split nest<f><g>
Per exam and split: the preprocessed input (3 x Z x Y x X, nnU-Net z-scored T2W / ADC / HBV, 3 x 0.5 x 0.5 mm) is
run through the network in tiles of the plan's patch size (no mirroring), and the output of decoder stage 3
(128 channels, stride 1 x 4 x 4 = 3 x 2 x 2 mm) is averaged over overlapping tiles. Each item region (crop grid,
96 x 96, kept slices) is mapped to the native T2W grid (gland box + kept slices, as in native_eval.py), then to the
preprocessed grid (crop bbox + resampling factor) and to feature cells; descriptor = pixel-weighted mean over the
region's cells + max over its core's cells (256 floats), as for the ResNet / ProFound content. Gland likewise.
The network sees the three sequences together, so the descriptor is joint, not per channel.
Writes <items>/nnunet_fold<f>.npy (aligned with fold<f>.pkl items) and <items>/nnunet_gland.pkl {f: {study: vec}}.

  CUDA_VISIBLE_DEVICES=3 /data/sota/envs/nnunet/bin/python scripts/hvdb_nnunet_features.py --boxes /data/hvdb/boxes.pkl
  (boxes: python scripts/hvdb_nnunet_features.py --make-boxes, CPU, main venv)
"""
import argparse
import json
import os
import pickle
import time

import numpy as np

RES = "/data/auroc/nnunet/results/Dataset503_PicaiLesionsNested/nnUNetTrainerCELoss_250epochs__nnUNetPlans__3d_fullres"
PRE = "/data/auroc/nnunet/preprocessed/Dataset503_PicaiLesionsNested"
RES_LOCO = "/data/hvdb/nnunet/results/Dataset504_PicaiLesionsLOCO/nnUNetTrainerCELoss_250epochs__nnUNetPlans__3d_fullres"
PRE_LOCO = "/data/hvdb/nnunet/preprocessed/Dataset504_PicaiLesionsLOCO"


BX = {}


def _box(key):
    import SimpleITK as sitk
    D, files, nsl = BX["D"], BX["files"], BX["nsl"]
    t2w = sitk.ReadImage(files[key]["t2w"], sitk.sitkFloat32)
    gl = D.read_anatomy("/data/picai_labels", key, t2w)[0]
    y0, y1, x0, x1 = D.square_box(gl, 0.25, gl.shape)
    area = (y1 - y0) * (x1 - x0)
    kept = [z for z in range(gl.shape[0]) if gl[z, y0:y1, x0:x1].sum() >= 0.02 * area]
    assert len(kept) == nsl[int(key.split("_")[1])], key
    return key, {"shape": gl.shape, "box": (y0, y1, x0, x1), "kept": kept}


def make_boxes(a):
    """Per exam: native T2W shape, crop box and kept slices, recomputed exactly as the slice file was built."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from multiprocessing import get_context
    from mri_hdc import data as D
    files = D.index_mha_files("/data/picai_images")
    d = np.load("/data/picai_all_masks.npz", mmap_mode="r")
    keys = sorted({f"{int(p)}_{int(s)}" for p, s in zip(d["patient_id"], d["study_id"])})
    nsl = {}
    for s in d["study_id"]:
        nsl[int(s)] = nsl.get(int(s), 0) + 1

    BX.update(files=files, nsl=nsl, D=D)
    with get_context("fork").Pool(a.workers) as p:
        out = dict(p.map(_box, keys, chunksize=4))
    pickle.dump(out, open(a.boxes, "wb"))
    print("boxes", len(out))


def tiles(n, p, align):
    if n <= p:
        return [0]
    k = int(np.ceil((n - p) / (p / 2))) + 1
    st = np.linspace(0, n - p, k)
    return sorted({int(round(s / align) * align) if int(round(s / align) * align) <= n - p else n - p for s in st})


def features(net, x, patch, stride, C, torch, device="cuda"):
    """x (3, Z, Y, X) -> averaged decoder-stage features (C, ceil(Z/sz), ceil(Y/sy), ceil(X/sx))."""
    pad = [max(0, p - n) for p, n in zip(patch, x.shape[1:])]
    x = np.pad(x, [(0, 0)] + [(0, q) for q in pad])
    shp = [int(np.ceil(n / s)) for n, s in zip(x.shape[1:], stride)]
    acc = torch.zeros((C, *shp), device=device)
    cnt = torch.zeros(shp, device=device)
    grab = {}
    h = net.decoder.stages[3].register_forward_hook(lambda m, i, o: grab.__setitem__("f", o))
    for z in tiles(x.shape[1], patch[0], stride[0]):
        for y in tiles(x.shape[2], patch[1], stride[1]):
            for xx in tiles(x.shape[3], patch[2], stride[2]):
                t = torch.from_numpy(x[None, :, z:z + patch[0], y:y + patch[1], xx:xx + patch[2]]).to(device)
                with torch.no_grad(), torch.autocast(device, dtype=torch.float16 if device == "cuda" else torch.bfloat16):
                    net(t)
                f = grab["f"][0].float()
                zs, ys, xs = z // stride[0], y // stride[1], xx // stride[2]
                acc[:, zs:zs + f.shape[1], ys:ys + f.shape[2], xs:xs + f.shape[3]] += f
                cnt[zs:zs + f.shape[1], ys:ys + f.shape[2], xs:xs + f.shape[3]] += 1
    h.remove()
    return (acc / cnt.clamp(min=1)).cpu().numpy()


def region_cells(mask_flat, box, props, stride, fshape):
    """Crop-grid region (flat indices into (n_kept, 96, 96)) -> feature-cell indices (with pixel counts) of the
    preprocessed grid, plus the cells of its 1-px in-plane-eroded core."""
    from scipy import ndimage
    n = len(box["kept"])
    K = np.zeros(n * 96 * 96, bool)
    K[mask_flat] = True
    K = K.reshape(n, 96, 96)
    core = ndimage.binary_erosion(K, np.ones((1, 3, 3), bool))
    if not core.any():
        core = K
    y0, y1, x0, x1 = box["box"]
    lo = [b[0] for b in props["bbox_used_for_cropping"]]
    sc = np.array(props["shape_after_cropping_and_before_resampling"], float)
    pre = np.array(props["shape_after_resampling"] if "shape_after_resampling" in props else fshape, float)

    def cells(M):
        j, yy, xx = np.nonzero(M)
        z = np.array(box["kept"])[j]
        ny = y0 + (yy + 0.5) * (y1 - y0) / 96 - 0.5
        nx = x0 + (xx + 0.5) * (x1 - x0) / 96 - 0.5
        c = np.stack([z - lo[0], ny - lo[1], nx - lo[2]], 1).astype(float)
        p = (c + 0.5) * pre / sc - 0.5
        q = np.floor(p / np.array(stride)).astype(int)
        q = np.clip(q, 0, np.array(fshape) - 1)
        return np.ravel_multi_index(q.T, fshape)
    return np.bincount(cells(K), minlength=int(np.prod(fshape))), np.unique(cells(core))


def pool(F, w, core):
    C = F.shape[0]
    Ff = F.reshape(C, -1)
    u = np.nonzero(w)[0]
    return np.concatenate([Ff[:, u] @ w[u] / w.sum(), Ff[:, core].max(1)]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="/data/hvdb/items")
    ap.add_argument("--boxes", default="/data/hvdb/boxes.pkl")
    ap.add_argument("--make-boxes", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--splits", default="all")
    ap.add_argument("--checkpoint", default="checkpoint_final.pth")
    ap.add_argument("--mode", default="nested", choices=["nested", "outer", "loco"],
                    help="nested: query items from fold<f>, database / validation items from nest<f><g> (independently "
                         "trained networks, so feature channels are not aligned across splits); outer: every item of "
                         "outer fold f from the single detector fold<f> (trained without fold f; the database items "
                         "are its training data) -> nnunet1_*; loco: every item of loco_<C>.pkl from the Dataset504 "
                         "detector trained without centre C (hvdb_loco_dataset.py) -> nnunetL_fold<C>.npy")
    ap.add_argument("--results", default="", help="override the trained-model folder (e.g. the Dataset505 1,000-epoch detectors) "
                    "for --mode outer; fold<f> of that folder is used for outer fold f")
    ap.add_argument("--device", default="cuda", help="cuda or cpu (inference only)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tag", default="", help="output prefix override (e.g. nnunet505)")
    a = ap.parse_args()
    if a.make_boxes:
        return make_boxes(a)
    import blosc2
    import torch
    import nnunetv2.inference.predict_from_raw_data as PR
    from nnunetv2.training.nnUNetTrainer.variants.loss.nnUNetTrainerCELoss import nnUNetTrainerCELoss
    _find = PR.recursive_find_trainer_class_by_name  # the 250-epoch CE trainer only changes num_epochs
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    # custom trainers only change epochs / loss; any nnUNetTrainer builds the same network for inference
    PR.recursive_find_trainer_class_by_name = lambda n, *a_: nnUNetTrainerCELoss if n == "nnUNetTrainerCELoss_250epochs" \
        else nnUNetTrainer if n == "nnUNetTrainerFocalCE_1000epochs" else _find(n, *a_)
    nnUNetPredictor = PR.nnUNetPredictor
    res = a.results or (RES_LOCO if a.mode == "loco" else RES)
    names = json.load(open(os.path.join(PRE_LOCO if a.mode == "loco" else PRE, "split_names.json")))
    plans = json.load(open(os.path.join(PRE, "nnUNetPlans.json")))["configurations"]["3d_fullres"]
    patch = plans["patch_size"]
    strides = plans["architecture"]["arch_kwargs"]["strides"]
    stride = tuple(int(np.prod([s[ax] for s in strides[:3]])) for ax in range(3))  # decoder stage 3 = encoder stage 2
    C = plans["architecture"]["arch_kwargs"]["features_per_stage"][2]
    boxes = pickle.load(open(a.boxes, "rb"))
    keys = ["PCNN", "RUMC", "ZGT"] if a.mode == "loco" else list(range(5))
    items = {f: pickle.load(open(os.path.join(a.items, f"loco_{f}.pkl" if a.mode == "loco" else f"fold{f}.pkl"), "rb"))["items"]
             for f in keys}
    meta = pickle.load(open(os.path.join(a.items, "fixed.pkl"), "rb"))
    ex = meta["exams"]
    tag = a.tag or {"nested": "nnunet", "outer": "nnunet1", "loco": "nnunetL"}[a.mode]
    tmp = os.path.join(a.items, f"{tag}_tmp")
    os.makedirs(tmp, exist_ok=True)
    nsplit = {"nested": 25, "outer": 5, "loco": 3}[a.mode]
    todo = range(nsplit) if a.splits == "all" else [int(s) for s in a.splits.split(",")]
    t_all = time.time()
    for s in todo:
        op = os.path.join(tmp, f"split{s}.pkl")
        if os.path.exists(op):
            continue
        nm = names[s]
        f = nm[5:] if a.mode == "loco" else int(nm[-1]) if nm.startswith("fold") else int(nm[4])
        roles = ("query",) if nm.startswith("fold") else ("db", "val")
        g = f if nm.startswith(("fold", "loco")) else int(nm[5])
        want = {}
        for i, it in enumerate(items[f]):
            if a.mode in ("outer", "loco") or (it["role"] in roles and ex[it["study"]]["efold"] == g):
                want.setdefault(it["study"], []).append(i)
        torch.set_num_threads(a.threads)
        p = nnUNetPredictor(use_mirroring=False, device=torch.device(a.device, 0) if a.device == "cuda" else torch.device("cpu"), verbose=False)
        p.initialize_from_trained_model_folder(res, use_folds=(s,), checkpoint_name=a.checkpoint)
        net = p.network.to(a.device).eval()
        out, gland, t0 = {}, {}, time.time()
        for study, idx in sorted(want.items()):
            key = f"{ex[study]['patient']}_{study}"
            x = np.asarray(blosc2.open(os.path.join(PRE, "nnUNetPlans_3d_fullres", f"{key}.b2nd"))[:], np.float32)
            props = pickle.load(open(os.path.join(PRE, "nnUNetPlans_3d_fullres", f"{key}.pkl"), "rb"))
            props["shape_after_resampling"] = x.shape[1:]
            F = features(net, x, patch, stride, C, torch, device=a.device)
            fs = F.shape[1:]
            for i in idx:
                w, core = region_cells(items[f][i]["mask"], boxes[key], props, stride, fs)
                out[i] = pool(F, w, core)
            gm = np.flatnonzero(meta["gland_masks"][study]) if "gland_masks" in meta else None
            if gm is None:
                d = np.load("/data/picai_all_masks.npz", mmap_mode="r")
                rows = np.where(np.asarray(d["study_id"]) == study)[0]
                rows = rows[np.argsort(np.asarray(d["slice_z"])[rows])]
                gm = np.flatnonzero(np.asarray(d["gland_mask"][rows]) > 0)
            w, core = region_cells(gm, boxes[key], props, stride, fs)
            gland[study] = pool(F, w, core)
        pickle.dump({"f": f, "items": out, "gland": gland, "s_per_exam": (time.time() - t0) / max(1, len(want))},
                    open(op, "wb"))
        print(f"split {s} {nm}: {len(want)} exams, {(time.time() - t0) / max(1, len(want)):.2f} s/exam", flush=True)
    if all(os.path.exists(os.path.join(tmp, f"split{s}.pkl")) for s in range(nsplit)):
        arr = {f: np.full((len(items[f]), 2 * C), np.nan, np.float32) for f in keys}
        gl = {f: {} for f in keys}
        for s in range(nsplit):
            r = pickle.load(open(os.path.join(tmp, f"split{s}.pkl"), "rb"))
            for i, v in r["items"].items():
                arr[r["f"]][i] = v
            if names[s].startswith("fold"):
                gl[r["f"]].update(r["gland"])  # query exams: outer model
            else:
                gl[r["f"]].update(r["gland"])  # database / validation exams of fold f: nested model
        for f in keys:
            assert not np.isnan(arr[f]).any(), f
            np.save(os.path.join(a.items, f"{tag}_fold{f}.npy"), arr[f])
        pickle.dump(gl, open(os.path.join(a.items, f"{tag}_gland.pkl"), "wb"))
        print(f"done {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
