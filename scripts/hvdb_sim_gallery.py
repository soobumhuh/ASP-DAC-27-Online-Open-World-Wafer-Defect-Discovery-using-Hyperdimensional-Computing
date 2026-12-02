#!/usr/bin/env python3
"""Gallery data for the similarity-trained image vector: fold-0 ground-truth lesion queries (out-of-fold) and their
5 nearest database regions (other patients) under the trained head vs random projection (SimHash). Thumbnails =
T2W and ADC of the region's largest slice, 96 x 96 crop, region outlined. PI-CAI public data only.
Writes /data/hvdb/sim/gallery.json (base64 PNGs + labels)."""
import base64
import io
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import ndimage  # noqa: E402
import hvdb_eval as V  # noqa: E402
from mri_hdc import hvdb as H  # noqa: E402
import hvdb_sim as S  # noqa: E402

meta, data = V.load(S.ITEMS)
F = V.Fold(0, data[0], meta, S.FIELDS)
bits = pickle.load(open(f"{S.OUT}/cv_bits.pkl", "rb"))[0]
d = np.load("/data/picai_all_masks.npz")
imgs, sid, sz = d["images"], d["study_id"], d["slice_z"]
rows = {}
for i in np.lexsort((sz, sid)):
    rows.setdefault(int(sid[i]), []).append(int(i))
GN = {0: "benign", 1: "ISUP1 exam", 2: "ISUP 2", 3: "ISUP ≥3"}
ZN = {0: "–", 1: "PZ", 2: "TZ"}


def thumb(i):
    it = F.items[i]
    r = rows[it["study"]]
    shape = (len(r), 96, 96)
    K = np.zeros(int(np.prod(shape)), bool)
    K[it["mask"]] = True
    K = K.reshape(shape)
    j = int(np.argmax(K.sum((1, 2))))
    fig, ax = plt.subplots(1, 2, figsize=(2.4, 1.2), dpi=100)
    edge = K[j] ^ ndimage.binary_erosion(K[j])
    for a, ch in zip(ax, (0, 1)):
        im = imgs[r[j], ch].astype(np.float32)
        a.imshow(im, cmap="gray", vmin=np.percentile(im, 1), vmax=np.percentile(im, 99))
        yy, xx = np.nonzero(edge)
        a.scatter(xx, yy, s=0.4, c="#ff4d4d", marker="s", linewidths=0)
        a.axis("off")
    plt.subplots_adjust(0, 0, 1, 1, 0.02, 0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def label(i):
    return {"grade": GN[int(bits["cls"][i])], "zone": ZN.get(int(F.zone[i]), "–"), "centre": str(F.centre[i]),
            "kind": "lesion" if F.kind[i] == "gt" else "candidate"}


qi = np.where((F.role == "query") & (F.kind == "gt"))[0]
di = np.where(F.db & np.isin(F.kind, ["gt", "cand"]))[0]
rng = np.random.default_rng(3)
pick = []
for g in (2, 3):
    for z in (1, 2):
        c = [i for i in qi if bits["cls"][i] == g and F.zone[i] == z]
        if c:
            pick.append(int(rng.choice(c)))
out = []
for i in pick:
    row = {"query": {"img": thumb(i), **label(i)}}
    for name in ("sim", "simhash"):
        P = bits[name]
        dist = H.HammingIndex(P[di]).dist(P[i:i + 1])[0].astype(float)
        dist[F.patient[di] == F.patient[i]] = np.inf
        nn = di[np.argsort(dist, kind="stable")[:5]]
        row[name] = [{"img": thumb(j), **label(j), "dist": int(dist[np.where(di == j)[0][0]])} for j in nn]
    out.append(row)
json.dump(out, open(f"{S.OUT}/gallery.json", "w"))
print(len(out), "queries")
