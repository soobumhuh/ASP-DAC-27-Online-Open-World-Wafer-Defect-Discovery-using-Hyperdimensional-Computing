#!/usr/bin/env python3
"""Similar-case figure for the Liss meeting: one Liss query region and its 5 nearest stored regions from the
hypervector store (default store v1), with every Liss item excluded from the gallery (source != 'liss').

Distance = Hamming distance summed over the region blocks used by the store (content + record, 2 x 2048 bits).
Crops come from each source's 96 x 96 slice file (the grid the store's region masks live on), slice with the largest
region area; T2W and ADC channels shown with the region outline.

  .venv/bin/python scripts/liss_meeting_simcase.py --query liss:liss_5805:r0 --out results/liss_meeting
"""
import argparse
import csv
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STORE_CODE = "/data/hvdb/repo_db"
SLICES = {"picai": "/data/picai_all_masks.npz", "p158": "/data/sota/external/prostate158/slices.npz",
          "liss": "/data/liss_work/r2/slices.npz"}
JOBS = "/data/hvdb/store/jobs_{}.pkl"
ZONE = {1: "PZ", 2: "TZ", 0: "other"}
SRC = {"picai": "PI-CAI", "p158": "Prostate158", "liss": "UCSD (Liss)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="/data/hvdb/store/v1")
    ap.add_argument("--query", default="liss:liss_5805:r0")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, STORE_CODE)
    from mri_hdc.hvdb_store import HVStore
    st = HVStore(a.store)
    t = st.tables["regions"]
    hits = st.query_by_id("regions", a.query, k=a.k, flt={"source": ("!=", "liss")})
    qi = int(np.where(t.meta["id"] == a.query)[0][0])
    q = t.row(qi)
    lab = {r["pds"]: r for r in csv.DictReader(open("/data/liss_work/labels_deid.csv"))}
    pds = "PDS" + q["exam"].split("_")[1]
    qgg = lab.get(pds, {}).get("gg", "")
    items = [(q, None)] + hits

    jobs, slc = {}, {}
    def crop(row):
        src = row["source"]
        if src not in jobs:
            jobs[src] = {j["exam"]: j for j in pickle.load(open(JOBS.format(src), "rb"))}
            slc[src] = np.load(SLICES[src], mmap_mode="r")
        j = jobs[src][row["exam"]]
        r = j["regions"][int(row["id"].rsplit(":r", 1)[1])]
        assert len(r["mask"]) == row["size_vox"], (row["id"], len(r["mask"]), row["size_vox"])
        m = np.zeros(int(np.prod(j["shape"])), bool)
        m[r["mask"]] = True
        m = m.reshape(j["shape"])
        d = slc[src]
        rows = np.where(d["study_id"] == j["study"])[0]
        rows = rows[np.argsort(d["slice_z"][rows])]
        assert [int(z) for z in d["slice_z"][rows]] == list(j["slice_z"]), row["id"]
        z = int(np.argmax(m.sum((1, 2))))
        return np.asarray(d["images"][rows[z]], np.float32), m[z]

    n = len(items)
    fig, ax = plt.subplots(2, n, figsize=(2.75 * n, 6.4))
    out = []
    for c, (row, dist) in enumerate(items):
        img, m = crop(row)
        for rr, (ch, name) in enumerate(((0, "T2W"), (1, "ADC"))):
            x = img[ch]
            lo, hi = np.percentile(x, [1, 99.5])
            ax[rr, c].imshow(x, cmap="gray", vmin=lo, vmax=hi)
            ax[rr, c].contour(m, [0.5], colors="yellow" if c else "lime", linewidths=1.2)
            ax[rr, c].set_xticks([])
            ax[rr, c].set_yticks([])
            if c == 0:
                ax[rr, c].set_ylabel(name, fontsize=12)
        zone = ZONE.get(int(row["zone"]), "?")
        if c == 0:
            gg = f"GG{int(float(qgg))} (exam, biopsy)" if qgg else "GG n/a"
            head = f"QUERY  {pds}\n{gg}\n{zone} · UCSD (Liss)\nmodel conf {row['det_score']:.2f}"
        else:
            isup = row["region_isup"]
            if row["kind"] == "gt":
                gg = f"GG{isup} lesion (expert)"
            elif isup is not None and isup >= 0:
                gg = f"GG{isup} candidate" if isup > 0 else "benign candidate"
            else:
                gg = f"candidate, exam {'csPCa' if row['case_cspca'] else 'no csPCa'}"
            head = f"#{c}  Hamming {int(dist)}\n{gg}\n{zone} · {SRC[row['source']]} {row['centre']}\n"
            head += f"model conf {row['det_score']:.2f}" if row["kind"] == "cand" else "ground-truth outline"
        ax[0, c].set_title(head, fontsize=9.5, loc="left")
        out.append({"rank": c, "id": row["id"] if c else f"query {pds}", "source": SRC[row["source"]],
                    "centre": row["centre"], "kind": row["kind"], "zone": zone,
                    "region_grade_group": row["region_isup"] if c else (qgg or "n/a"),
                    "exam_cspca": row["case_cspca"], "hamming_content_plus_record": int(dist) if c else 0,
                    "det_score": round(float(row["det_score"]), 3) if row["det_score"] is not None else ""})
    fig.suptitle(f"Similar-case retrieval, hypervector store {os.path.basename(a.store)}: query lesion from a UCSD "
                 f"exam and its {a.k} nearest stored lesions (UCSD items excluded)\n"
                 "distance = Hamming over content + record hypervectors (2 x 2048 bits; random pair ~2048). "
                 "96 x 96 gland crops, slice of largest region area", fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    p = os.path.join(a.out, f"similar_cases_{pds}.png")
    fig.savefig(p, dpi=120)
    with open(os.path.join(a.out, f"similar_cases_{pds}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    for o in out:
        print(o)


if __name__ == "__main__":
    main()
