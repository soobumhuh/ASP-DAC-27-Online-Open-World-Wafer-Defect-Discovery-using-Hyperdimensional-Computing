#!/usr/bin/env python3
"""Stronger csPCa nnU-Net detector for the AUROC track (GPU 3): Dataset505 = Dataset502 data / plans with the 5
official PI-CAI folds (symlinked, read-only), trainer nnUNetTrainerFocalCE_1000epochs = 0.5 cross-entropy + 0.5 focal
loss (gamma 2) with deep supervision, 1,000 epochs (the PI-CAI nnU-Net baseline trains with focal + CE; a Dice term
was dropped because in this project's Dataset503 run Dice saturated the softmax and made the max-probability patient
score useless), final checkpoint, validation (= the held-out fold) with mirroring TTA and softmax export (--npz).

  python scripts/auroc_up_nnunet.py dataset
  bash /data/auroc/up/nnunet/chain.sh <fold>        (in tmux, GPU 3)
"""
import json
import os
import sys

S502 = "/data/sota/nnunet/preprocessed/Dataset502_PicaiLesions"
RAW502 = "/data/sota/nnunet/raw/Dataset502_PicaiLesions"
B = "/data/auroc/up/nnunet"
NAME = "Dataset505_PicaiLesionsUp"

if sys.argv[1:] == ["dataset"]:
    T, R = f"{B}/preprocessed/{NAME}", f"{B}/raw/{NAME}"
    os.makedirs(T, exist_ok=True)
    os.makedirs(R, exist_ok=True)
    for src, dst in ((f"{S502}/nnUNetPlans_3d_fullres", f"{T}/nnUNetPlans_3d_fullres"), (f"{S502}/gt_segmentations", f"{T}/gt_segmentations"),
                     (f"{RAW502}/imagesTr", f"{R}/imagesTr"), (f"{RAW502}/labelsTr", f"{R}/labelsTr")):
        if not os.path.exists(dst):
            os.symlink(src, dst)
    for f in ("dataset.json", "dataset_fingerprint.json", "splits_final.json"):
        open(f"{T}/{f}", "w").write(open(f"{S502}/{f}").read())
    open(f"{R}/dataset.json", "w").write(open(f"{S502}/dataset.json").read())
    p = json.load(open(f"{S502}/nnUNetPlans.json"))
    p["dataset_name"] = NAME
    json.dump(p, open(f"{T}/nnUNetPlans.json", "w"), indent=1)
    open(f"{B}/chain.sh", "w").write(f"""#!/bin/bash
export nnUNet_raw={B}/raw nnUNet_preprocessed={B}/preprocessed nnUNet_results={B}/results
export nnUNet_n_proc_DA=6 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=3
cd {B}
R=$nnUNet_results/{NAME}/nnUNetTrainerFocalCE_1000epochs__nnUNetPlans__3d_fullres/fold_$1
C=""; [ -f $R/checkpoint_latest.pth ] && C="--c"
/data/sota/envs/nnunet/bin/python {os.path.abspath(__file__)} train 505 3d_fullres $1 -tr nnUNetTrainerFocalCE_1000epochs --npz $C > {B}/logs/f$1.log 2>&1
echo done > {B}/fold$1.done
""")
    print("dataset + chain ready")
    sys.exit(0)

# ---------------- training entry (nnU-Net env)
import multiprocessing.reduction as red  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.multiprocessing  # noqa: E402,F401


def _rebuild(buf, dtype, shape):
    return torch.from_numpy(np.frombuffer(buf, dtype=dtype).reshape(shape).copy())


def _reduce(t):
    a = t.detach().cpu().contiguous().numpy()
    return _rebuild, (a.tobytes(), a.dtype.str, a.shape)


for cls in (torch.Tensor, torch.nn.parameter.Parameter):  # /dev/shm workaround as in train_ce.py
    red.ForkingPickler.register(cls, _reduce)

import nnunetv2.run.run_training as rt  # noqa: E402
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper  # noqa: E402
from nnunetv2.training.loss.robust_ce_loss import RobustCrossEntropyLoss  # noqa: E402
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer  # noqa: E402


class FocalCE(torch.nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.ce = RobustCrossEntropyLoss(reduction="none")
        self.gamma = gamma

    def forward(self, x, t):
        ce = self.ce(x, t)
        pt = torch.exp(-ce)
        return 0.5 * ce.mean() + 0.5 * (((1 - pt) ** self.gamma) * ce).mean()


class nnUNetTrainerFocalCE_1000epochs(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 1000

    def _build_loss(self):
        loss = FocalCE()
        if self.enable_deep_supervision:
            w = np.array([1 / (2 ** i) for i in range(len(self._get_deep_supervision_scales()))])
            w[-1] = 0
            loss = DeepSupervisionWrapper(loss, w / w.sum())
        return loss


_find = rt.recursive_find_trainer_class_by_name
rt.recursive_find_trainer_class_by_name = lambda n: nnUNetTrainerFocalCE_1000epochs if n == "nnUNetTrainerFocalCE_1000epochs" else _find(n)
if __name__ == "__main__" and sys.argv[1] == "train":
    sys.argv = [sys.argv[0]] + sys.argv[2:]
    rt.run_training_entry()
