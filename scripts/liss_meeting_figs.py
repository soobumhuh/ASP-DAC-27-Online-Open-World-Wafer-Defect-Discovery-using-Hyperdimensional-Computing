#!/usr/bin/env python3
"""Example-exam figures for the Liss meeting (de-identified copy only, study codes only, CPU).

Per exam, one axial slice through the main finding: T2W | ADC | RSIrs (meanFwdRev) | best_sota lesion map on T2W.
All panels are on the exam's T2W grid (the nnU-Net input of round 2, meanFwdRev DWI/ADC); RSIrs is resampled from
its own LPH frame (Mvxl2lph) with the same to_sitk() used for the model inputs, so orientation matches T2W.
The lesion map is rebuilt from the candidates stored by apply_final.py (round-2 run r2/eval_meanfr): each candidate
mask painted with its re-scored confidence on the native grid, exactly as native_case() does for picai_eval.
The slice is the one with the largest area of the top-confidence candidate.

  .venv/bin/python scripts/liss_meeting_figs.py --exams PDS5805,PDS5097,PDS6817 --out results/liss_meeting
"""
import argparse
import csv
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
from skimage.transform import resize

import _path  # noqa: F401
from mri_hdc import data as D
from external_liss import pick_series, to_sitk, vol

W = "/data/liss_work"
R2 = os.path.join(W, "r2")
ROOT = "/data/liss_deid/imagined_export"


def det_map(key, shape, cands, t2, seg):
    gl = D.read_anatomy("", key, t2, seg_dir=seg)[0]
    y0, y1, x0, x1 = D.square_box(gl, 0.25, gl.shape)
    area = (y1 - y0) * (x1 - x0)
    kept = [z for z in range(gl.shape[0]) if gl[z, y0:y1, x0:x1].sum() >= 0.02 * area]
    assert len(kept) == shape[0]
    det = np.zeros(gl.shape, np.float32)
    top = np.zeros(gl.shape, bool)
    best = max((c for _, c in cands), default=None)
    for mask, conf in sorted(cands, key=lambda t: t[1]):
        m = np.zeros(int(np.prod(shape)), bool)
        m[mask] = True
        m = m.reshape(shape)
        for j, z in enumerate(kept):
            if m[j].any():
                up = resize(m[j].astype(np.float32), (y1 - y0, x1 - x0), order=0, preserve_range=True,
                            anti_aliasing=False) > 0.5
                det[z, y0:y1, x0:x1][up] = np.maximum(det[z, y0:y1, x0:x1][up], conf)
                if conf == best:
                    top[z, y0:y1, x0:x1][up] = True
    return det, top, gl, (y0, y1, x0, x1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exams", required=True)
    ap.add_argument("--run", default=os.path.join(R2, "eval_meanfr"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lab = {r["pds"]: r for r in csv.DictReader(open(os.path.join(W, "labelled_scores.csv")))}
    pk = pickle.load(open(os.path.join(a.run, "cases.pkl"), "rb"))
    cands = {k: (shape, c) for k, shape, c in pk["candidates"]}
    rows = []
    for pds in a.exams.split(","):
        key = "liss_" + pds[3:]
        t2 = sitk.ReadImage(os.path.join(R2, "nnunet_in", key + "_0000.nii.gz"), sitk.sitkFloat32)
        adc = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(R2, "nnunet_in", key + "_0001.nii.gz")))
        s, _ = pick_series(os.path.join(ROOT, pds))
        rsv = vol(s, "meanFwdRev_RSIrs") if os.path.exists(os.path.join(s, "meanFwdRev_RSIrs.mat")) else vol(s, "RSIrs")
        rs = D.on_grid(to_sitk(rsv), t2, False)
        pcv = vol(s, "prostate_contour_DWI_space")
        pc = D.on_grid(to_sitk(pcv), t2, True) > 0.5
        shape, cl = cands[key]
        det, top, gl, (y0, y1, x0, x1) = det_map(key, shape, cl, t2, os.path.join(R2, "seg"))
        t2a = sitk.GetArrayFromImage(t2)
        z = int(np.argmax(top.sum((1, 2)))) if top.any() else int(np.argmax(gl.sum((1, 2))))
        # crop: gland box with margin
        cy, cx, h = (y0 + y1) // 2, (x0 + x1) // 2, int(max(y1 - y0, x1 - x0) * 0.75)
        ys, xs = slice(max(cy - h, 0), cy + h), slice(max(cx - h, 0), cx + h)
        r = lab[pds]
        score = float(pk["case_pred"][key])  # round-2 run (meanFwdRev DWI/ADC)
        mx_rs = float(rs[pc].max()) if pc.any() else np.nan
        gg = r["gg"] and f"GG{int(float(r['gg']))}" or "GG n/a"
        title = (f"{pds}   {gg}   PI-RADS {r['pirads'].replace('.0', '')}   |   our patient score {score:.2f}   |   "
                 f"max RSIrs in prostate {mx_rs:.0f}")
        fig, ax = plt.subplots(1, 4, figsize=(15, 4.6))
        def show(i, img, name, **kw):
            im = ax[i].imshow(img[z][ys, xs], cmap=kw.pop("cmap", "gray"), **kw)
            ax[i].set_title(name, fontsize=12)
            ax[i].axis("off")
            return im
        t2s = t2a[z][ys, xs]
        lo, hi = np.percentile(t2s, [1, 99.5])
        show(0, t2a, "T2W", vmin=lo, vmax=hi)
        im = show(1, adc, "ADC (µm²/s)", vmin=0, vmax=2500)
        plt.colorbar(im, ax=ax[1], fraction=0.046, pad=0.02)
        im = show(2, rs, "RSIrs (meanFwdRev)", cmap="inferno", vmin=0, vmax=max(150, np.percentile(rs[pc], 99.9)))
        plt.colorbar(im, ax=ax[2], fraction=0.046, pad=0.02)
        for i in (1, 2):
            ax[i].contour(pc[z][ys, xs], [0.5], colors="c", linewidths=0.8)
        show(3, t2a, "best_sota lesion map on T2W", vmin=lo, vmax=hi)
        d = np.ma.masked_less_equal(det[z][ys, xs], 0)
        im = ax[3].imshow(d, cmap="jet", vmin=0, vmax=1, alpha=0.5)
        plt.colorbar(im, ax=ax[3], fraction=0.046, pad=0.02)
        ax[3].contour(gl[z][ys, xs], [0.5], colors="w", linewidths=0.6)
        fig.suptitle(title, fontsize=13)
        fig.text(0.5, 0.01, "cyan = RSI export prostate contour; white = our gland segmentation; "
                 "lesion-map colour = re-scored candidate confidence. Slice through the top candidate.",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=[0, 0.03, 1, 0.95])
        p = os.path.join(a.out, f"exam_{pds}.png")
        fig.savefig(p, dpi=110)
        plt.close(fig)
        rows.append({"study_code": pds, "grade_group": r["gg"], "pirads": r["pirads"], "our_score": round(score, 3),
                     "max_rsirs_meanfr_export_contour": round(mx_rs, 1),
                     "max_rsirs_fwd_export_contour_auroc_comparator": round(float(r["max_rsirs_export_contour"]), 1),
                     "n_candidates": len(cl), "slice": z, "slice_of": t2a.shape[0], "figure": os.path.basename(p)})
        print(rows[-1], flush=True)
    with open(os.path.join(a.out, "exam_figures.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
