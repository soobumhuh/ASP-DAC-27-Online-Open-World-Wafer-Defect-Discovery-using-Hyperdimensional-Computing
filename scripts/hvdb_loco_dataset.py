#!/usr/bin/env python3
"""Dataset504_PicaiLesionsLOCO: model-level leave-one-centre-out csPCa nnU-Net detectors for the HVDB A1 content.

The same images / expert lesion labels / plans as Dataset502 (= Dataset503, the AUROC track's detector; PI-CAI only,
symlinked read-only) with 3 splits, one per held-out PI-CAI centre (alphabetical: 0 = PCNN, 1 = RUMC, 2 = ZGT):
  train  every exam of the other two centres except a seeded 10% (stratified by csPCa, rng 500 + i)
  val    that 10% of the other two centres: nnU-Net's end-of-training validation and its pseudo-dice logging only,
         so the held-out centre never enters training, checkpoint choice or logging (checkpoint_final is used)
The held-out centre's exams are predicted afterwards only for feature extraction.
Trainer / settings as the AUROC track: nnUNetTrainerCELoss_250epochs, 3d_fullres (/data/auroc/nnunet/train_ce.py).

  python scripts/hvdb_loco_dataset.py
  bash /data/hvdb/nnunet/chain.sh <worker> <n_workers>     # GPU 3 (written here, not started)
"""
import csv
import json
import os

import numpy as np

S502 = "/data/sota/nnunet/preprocessed/Dataset502_PicaiLesions"
RAW502 = "/data/sota/nnunet/raw/Dataset502_PicaiLesions"
BASE = "/data/hvdb/nnunet"
NAME = "Dataset504_PicaiLesionsLOCO"
T, R = f"{BASE}/preprocessed/{NAME}", f"{BASE}/raw/{NAME}"
CENTRES = ["PCNN", "RUMC", "ZGT"]

os.makedirs(T, exist_ok=True)
os.makedirs(R, exist_ok=True)
os.makedirs(f"{BASE}/results", exist_ok=True)
os.makedirs(f"{BASE}/logs", exist_ok=True)
for src, dst in ((f"{S502}/nnUNetPlans_3d_fullres", f"{T}/nnUNetPlans_3d_fullres"),
                 (f"{S502}/gt_segmentations", f"{T}/gt_segmentations"),
                 (f"{RAW502}/imagesTr", f"{R}/imagesTr"), (f"{RAW502}/labelsTr", f"{R}/labelsTr")):
    if not os.path.exists(dst):
        os.symlink(src, dst)
for f in ("dataset.json", "dataset_fingerprint.json"):
    open(f"{T}/{f}", "w").write(open(f"{S502}/{f}").read())
open(f"{R}/dataset.json", "w").write(open(f"{S502}/dataset.json").read())
p = json.load(open(f"{S502}/nnUNetPlans.json"))
p["dataset_name"] = NAME
json.dump(p, open(f"{T}/nnUNetPlans.json", "w"), indent=1)

allc = sorted(set().union(*[set(x["val"]) for x in json.load(open(f"{S502}/splits_final.json"))]))
ms = {r["study_id"]: r for r in csv.DictReader(open("/data/picai_labels/clinical_information/marksheet.csv"))}
centre = {k: ms[k.split("_")[1]]["center"] for k in allc}
pos = {k: int(ms[k.split("_")[1]]["case_csPCa"] == "YES") for k in allc}
out, names = [], []
for i, c in enumerate(CENTRES):
    pool = [k for k in allc if centre[k] != c]
    rng = np.random.default_rng(500 + i)
    val = []
    for flag in (0, 1):
        g = [k for k in pool if pos[k] == flag]
        val += list(rng.permutation(g)[: int(round(0.10 * len(g)))])
    val = sorted(val)
    out.append({"train": sorted(set(pool) - set(val)), "val": val})
    names.append(f"loco_{c}")
    assert not any(centre[k] == c for k in out[-1]["train"] + out[-1]["val"])
    print(c, "train", len(out[-1]["train"]), "val", len(val), "held out", sum(centre[k] == c for k in allc))
json.dump(out, open(f"{T}/splits_final.json", "w"))
json.dump(names, open(f"{T}/split_names.json", "w"))

open(f"{BASE}/chain.sh", "w").write(f"""#!/bin/bash
# Dataset504 (3 LOCO splits) 3d_fullres csPCa nnU-Net, CE loss, 250 epochs, on GPU 3. Worker $1 of $2.
export nnUNet_raw={BASE}/raw nnUNet_preprocessed={BASE}/preprocessed nnUNet_results={BASE}/results
export nnUNet_n_proc_DA=8 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=3
cd {BASE}
for f in $(seq $1 $2 2); do
  R=$nnUNet_results/{NAME}/nnUNetTrainerCELoss_250epochs__nnUNetPlans__3d_fullres/fold_$f
  [ -f $R/checkpoint_final.pth ] && continue
  C=""; [ -f $R/checkpoint_latest.pth ] && C="--c"
  /data/sota/envs/nnunet/bin/python /data/auroc/nnunet/train_ce.py 504 3d_fullres $f -tr nnUNetTrainerCELoss_250epochs $C > {BASE}/logs/f$f.log 2>&1
done
echo done > {BASE}/worker$1.done
""")
print("chain written:", f"{BASE}/chain.sh")
