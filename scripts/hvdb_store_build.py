#!/usr/bin/env python3
"""Persistent hypervector database (store v1), step 3: freeze the encoders and fill the store; ingest new sources.

  build    fit FrozenEncoders ONCE on PI-CAI (content standardisation on all PI-CAI grid patches, record level edges
           on all PI-CAI best_sota out-of-fold candidates, clinical level edges on all PI-CAI exams; no labels used by
           any encoder), create the store, insert the 1,500 PI-CAI exams (regions, patches, patients)
  ingest   insert an external source (p158 / liss) with the frozen encoders - nothing is refitted. The exam chain
           before this step is the existing one: segmenter + slices (external_prostate158.py / external_liss.py
           build) -> best_sota final model candidates (hvdb_ext_p158.py items / hvdb_liss_rsi.py items) ->
           hvdb_store_plan.py -> hvdb_store_features.py (frozen front end) -> this.
Payload: provenance (source, exam, study, slice, location, detector maps, front-end / encoder version) and labels
(grade, csPCa, lesion fraction; payload only). External sets carry only de-identified study codes.

  python scripts/hvdb_store_build.py build --store /data/hvdb/store/v1
  python scripts/hvdb_store_build.py ingest --store /data/hvdb/store/v1 --source p158
"""
import argparse
import csv
import glob
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mri_hdc import patient as PT  # noqa: E402
from mri_hdc import rescorer as RS  # noqa: E402
from mri_hdc.hvdb_store import FrozenEncoders, HVStore  # noqa: E402

S = "/data/hvdb/store"
CLIN_FIELDS = ["psad", "psa", "prostate_volume", "patient_age"]


def load(source, feat_dir=S):
    jobs = pickle.load(open(f"{S}/jobs_{source}.pkl", "rb"))
    feats = {}
    for p in glob.glob(f"{feat_dir}/feat_{source}_*.pkl"):
        for r in pickle.load(open(p, "rb")):
            feats[r["exam"]] = r
    missing = [j["exam"] for j in jobs if j["exam"] not in feats]
    assert not missing, f"{source}: {len(missing)} exams without features"
    return jobs, feats


def labels(source, jobs):
    """{exam: payload dict} with case-level labels (payload only) and clinical values when available."""
    out = {}
    if source == "picai":
        meta = pickle.load(open("/data/hvdb/items/fixed.pkl", "rb"))["exams"]
        rows = PT.read_marksheet("/data/picai_labels/clinical_information/marksheet.csv")
        for j in jobs:
            e, r = meta[j["study"]], rows[j["study"]]
            out[j["exam"]] = {"patient": e["patient"], "centre": e["centre"], "scanner": e["scanner"],
                              "case_cspca": e["cspca"], "case_isup": e["case_isup"], "gg": e["gg"], "cv_fold": e["efold"],
                              "psa": e["psa"], "psad": e["psad"], "volume": e["volume"],
                              "clin": {k: r.get(k) for k in CLIN_FIELDS}}
    elif source == "p158":
        import SimpleITK as sitk
        for j in jobs:
            p = f"/data/sota/external/prostate158/labels/{j['exam']}.nii.gz"
            pos = int((sitk.GetArrayFromImage(sitk.ReadImage(p)) > 0).any()) if os.path.exists(p) else None
            out[j["exam"]] = {"patient": j["study"], "centre": "Charite", "scanner": "NA", "case_cspca": pos,
                              "label_source": "reader1 PI-RADS>=4 outline", "clin": None}
    else:
        lab = {r["pds"]: r for r in csv.DictReader(open("/data/liss_work/labels_deid.csv"))}
        for j in jobs:
            code = "PDS" + j["exam"].split("_")[1]
            r = lab.get(code, {})
            gg = int(float(r["gg"])) if r.get("gg") not in (None, "") else None
            out[j["exam"]] = {"patient": j["study"], "centre": "UCSD", "scanner": "Siemens 3T", "gg": gg,
                              "case_cspca": (int(gg >= 2) if gg is not None else None),
                              "batch": "PDS68xx" if code.startswith("PDS68") else "other", "clin": None}
    return out


def insert(store, source, jobs, feats, lab, front_end):
    enc = store.enc
    ver = {"front_end": front_end["name"], "encoders": enc.version, "source": source}
    # ---- regions
    ids, cont, recs, pay = [], [], [], {}
    for j in jobs:
        f, L = feats[j["exam"]], lab[j["exam"]]
        for i, r in enumerate(j["regions"]):
            ids.append(f"{source}:{j['exam']}:r{i}")
            cont.append(f["regions"][i])
            recs.append(r["feats"])
            for k, v in {"exam": j["exam"], "study": j["study"], "patient": L["patient"], "kind": r["kind"],
                         "zone": r["zone"], "size_vox": r["size"], "det_score": r["conf"], "region_isup": r["isup"],
                         "region_cspca": r["tp"], "case_cspca": L.get("case_cspca"), "centre": L["centre"],
                         "scanner": L.get("scanner"), "maps": r["maps"], **ver}.items():
                pay.setdefault(k, []).append(v)
    if ids:
        store.tables["regions"].add(ids, {"content": enc.enc_content(np.array(cont, np.float32)),
                                          "record": enc.enc_record(recs)}, pay)
    # ---- patches (no detection involved)
    ids, cont, pay = [], [], {}
    for j in jobs:
        f, L = feats[j["exam"]], lab[j["exam"]]
        for (jj, r, c, gfr, pz, tz, lf, _), v in zip(j["patches"], f["patches"]):
            ids.append(f"{source}:{j['exam']}:p{jj}_{r}_{c}")
            cont.append(v)
            for k, val in {"exam": j["exam"], "patient": L["patient"], "slice": jj, "slice_z": j["slice_z"][jj],
                           "row": r, "col": c, "gland_frac": gfr, "pz_frac": pz, "tz_frac": tz,
                           "lesion_frac": (lf if source == "picai" else None), "case_cspca": L.get("case_cspca"),
                           "centre": L["centre"], **ver}.items():
                pay.setdefault(k, []).append(val)
    for s in range(0, len(ids), 50000):  # chunked encoding
        sl = slice(s, s + 50000)
        store.tables["patches"].add(ids[sl], {"content": enc.enc_content(np.array(cont[sl], np.float32))},
                                    {k: v[sl] for k, v in pay.items()})
    # ---- patients
    ids, blocks, pay = [], {b: [] for b in ("img", "img_record", "gland", "clin", "patient")}, {}
    has_rec, has_clin = [], []
    for j in jobs:
        f, L = feats[j["exam"]], lab[j["exam"]]
        cands = [(i, r) for i, r in enumerate(j["regions"]) if r["kind"] == "cand"]
        top = max(cands, key=lambda x: x[1]["conf"]) if cands else None
        gland = enc.enc_content(f["gland"][None].astype(np.float32))[0]
        img = enc.enc_content(f["regions"][top[0]][None].astype(np.float32))[0] if top else gland
        rec = enc.enc_record([top[1]["feats"]])[0] if top else None
        clin = enc.enc_clin([L["clin"]])[0] if L.get("clin") else None
        slots = {"IMG": img, "GLAND": gland, "CLIN": clin, "OMICS": None, "PATH": None}
        ids.append(f"{source}:{j['exam']}")
        blocks["img"].append(img), blocks["gland"].append(gland), blocks["patient"].append(enc.patient(slots))
        blocks["img_record"].append(rec if rec is not None else np.zeros(enc.D, np.uint8))
        blocks["clin"].append(clin if clin is not None else np.zeros(enc.D, np.uint8))
        has_rec.append(rec is not None), has_clin.append(clin is not None)
        for k, v in {"exam": j["exam"], "study": j["study"], "patient": L["patient"], "centre": L["centre"],
                     "scanner": L.get("scanner"), "case_cspca": L.get("case_cspca"), "gg": L.get("gg"),
                     "case_isup": L.get("case_isup"), "cv_fold": L.get("cv_fold"), "psa": L.get("psa"),
                     "psad": L.get("psad"), "batch": L.get("batch"), "n_candidates": len(cands),
                     "top_det_score": top[1]["conf"] if top else 0.0, "slots": "IMG,GLAND" + (",CLIN" if clin is not None else ""),
                     **ver}.items():
            pay.setdefault(k, []).append(v)
    t = store.tables["patients"]
    n0 = len(t.meta["id"])
    t.add(ids, {b: np.array(v) for b, v in blocks.items()}, pay)
    t.has["img_record"][n0:] = has_rec
    t.has["clin"][n0:] = has_clin
    print(f"{source}: +{len(jobs)} patients, regions / patches / patients now "
          f"{len(store.tables['regions'])} / {len(store.tables['patches'])} / {len(t)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["build", "ingest"])
    ap.add_argument("--store", default=f"{S}/v1")
    ap.add_argument("--source", default="p158")
    ap.add_argument("--feat-dir", default=S, help="front-end feature folder (v2: /data/hvdb/store/v2_feat)")
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.store, "manifest.json")) and a.stage == "build":
        raise SystemExit(f"{a.store} already exists; refusing to rebuild over it")
    front_end = json.load(open(f"{a.feat_dir}/front_end.json"))
    t0 = time.time()
    if a.stage == "build":
        jobs, feats = load("picai", a.feat_dir)
        cfg_fields = RS.NUM + ["a_mean", "a_p10", "rim"]
        ref_patch = np.concatenate([feats[j["exam"]]["patches"] for j in jobs]).astype(np.float32)
        ref_rec = [r["feats"] for j in jobs for r in j["regions"] if r["kind"] == "cand"]
        rows = PT.read_marksheet("/data/picai_labels/clinical_information/marksheet.csv")
        enc = FrozenEncoders(2048).fit(ref_patch, ref_rec, cfg_fields, rows, sorted(rows), CLIN_FIELDS)
        store = HVStore.create(a.store, enc, front_end)
        insert(store, "picai", jobs, feats, labels("picai", jobs), front_end)
    else:
        store = HVStore(a.store)
        jobs, feats = load(a.source, a.feat_dir)
        insert(store, a.source, jobs, feats, labels(a.source, jobs), front_end)
    store.save()
    print(f"{a.stage} {a.source if a.stage == 'ingest' else 'picai'} done in {time.time() - t0:.0f}s; counts {store.manifest['counts']}")


if __name__ == "__main__":
    main()
