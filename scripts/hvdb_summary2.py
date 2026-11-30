#!/usr/bin/env python3
"""Round-2 tables (other front ends, per-centre standardisation, harder T2) appended to results/hvdb/summary.md
(run hvdb_summary.py first, which rewrites the round-1 part) and written to results/hvdb/summary_round2.json.

  python scripts/hvdb_summary.py && python scripts/hvdb_summary2.py --eval /data/hvdb/eval2 --native /data/hvdb/native2
"""
import argparse
import json
import os
import pickle

import numpy as np
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--eval", default="/data/hvdb/eval2")
ap.add_argument("--native", default="/data/hvdb/native2")
ap.add_argument("--best", default="/data/sota/base/cv_clean_hknn_cases.pkl")
ap.add_argument("--out", default="results/hvdb")
ap.add_argument("--note", default="")
a = ap.parse_args()
R = json.load(open(os.path.join(a.eval, "hvdb2_results.json")))
K = pickle.load(open(a.best, "rb"))
best = {s: v for f in range(5) for s, v in K[("merged", f)]["case_pred"].items()}
fmt = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
f3 = lambda v: f"{v[0]:.3f}"
SRC = {"R": "ResNet-18 per channel", "B": "ProFound s1", "A": "nnU-Net detector, nested splits", "A1": "nnU-Net detector, one model per outer fold"}


def paired(path, n=1000):
    d = pickle.load(open(path, "rb"))
    y, v = d["y"], d["vote"]
    b = np.array([best[x] for x in d["study"]])
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        diffs.append(roc_auc_score(y[i], v[i]) - roc_auc_score(y[i], b[i]))
    return roc_auc_score(y, v) - roc_auc_score(y, b), np.percentile(diffs, [2.5, 97.5])


B = json.load(open(os.path.join(a.native, "boot_t7.json"))) if os.path.exists(os.path.join(a.native, "boot_t7.json")) else {}
L = ["", "---", "", "# Round 2: other content front ends, per-centre standardisation, harder T2", "",
     "Sources: " + ", ".join(f"{k} = {SRC[k]}" for k in R["sources"]) + ". Suffix _pc = per-centre standardisation "
     "of the content descriptor before the sign projection (mean / std of the database items of the item's own "
     "centre; training folds only). T2 hard = GT lesions vs best_sota false-positive candidates (same zone, 10-NN). "
     "Same protocol, folds and bootstrap as round 1. " + a.note, "",
     "## Headline (D = 2,048; patients k = 1 region)", "",
     "| item type | T1 p@10 | T1 mAP | Spearman ISUP | T2 easy | T2 hard (FP) | T3 p@10 | T3 vote AUROC | Δ vs best_sota [95% CI] | same-centre@10 regions / patients (base 0.41 / 0.39) | LOCO T1 p@10 | LOCO T3 AUROC | T7 PI-CAI (Δ [95% CI]) |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
out = {"results": R, "paired_t3": {}, "t7_bootstrap": B}
for t in R["types"] + ["random"]:
    r = R["regions"].get(f"{t}|D2048")
    p = R["patients"].get(f"{t}|D2048|k1")
    if r is None:
        continue
    ds, t7 = "-", "-"
    pv = os.path.join(a.eval, f"patient_vote_{t}_D2048_k1.pkl")
    if p and os.path.exists(pv):
        d, ci = paired(pv)
        out["paired_t3"][t] = [d, list(ci)]
        ds = f"{d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"
    nm = f"T7_{t}"
    if nm in B:
        c = B[nm]["cv_pooled"]["picai_score"]
        t7 = f"{c['value']:.3f} ({c['diff_vs_best_sota']:+.3f} [{c['diff_ci95'][0]:+.3f}, {c['diff_ci95'][1]:+.3f}])"
    L.append(f"| {t} | {fmt(r['p@10'])} | {f3(r['mAP'])} | {f3(r['spearman_isup'])} | {f3(r['T2_easy_auroc'])} | "
             f"{fmt(r['T2_hard_auroc'])} | {f3(p['p@10_cspca']) if p else '-'} | {fmt(p['vote_auroc']) if p else '-'} | "
             f"{ds} | {f3(r['same_centre'])} / {f3(p['same_centre']) if p else '-'} | "
             f"{f3(r['loco_p@10']) if 'loco_p@10' in r else '-'} | {f3(p['loco_vote_auroc']) if p else '-'} | {t7} |")
L += ["", "best_sota: PI-CAI 0.655, AP 0.475, AUROC 0.836 (native pooled). T7 = candidates scored only from database "
      "neighbours' TP labels, merged with the clinical record (w = 0.25), official picai_eval on the native grid; Δ = "
      "paired bootstrap vs best_sota.", "", "## All region rows (T1 / T2 / T4 / T5)", "",
      "| item | D | p@1 | p@10 | p@40 | mAP | Spearman | T2 easy | T2 hard | same-centre@10 (base) | same-scanner@10 (base) | LOCO p@10 | LOCO mAP | float p@10 | float mAP | recall@10 HV vs float |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for k, r in R["regions"].items():
    t, D = k.split("|")
    g = lambda m: f3(r[m]) if m in r else "-"
    L.append(f"| {t} | {D[1:]} | {g('p@1')} | {fmt(r['p@10'])} | {g('p@40')} | {fmt(r['mAP'])} | {g('spearman_isup')} | "
             f"{g('T2_easy_auroc')} | {g('T2_hard_auroc')} | {g('same_centre')} ({g('base_centre')}) | "
             f"{g('same_scanner')} ({g('base_scanner')}) | {g('loco_p@10')} | {g('loco_mAP')} | {g('float_p@10')} | "
             f"{g('float_mAP')} | {g('recall@10_vs_float')} |")
L += ["", "## All patient rows (T3 / T4)", "",
      "| item | D | k reg | p@10 csPCa | agree@10 | GG agree@10 | vote AUROC | LOCO p@10 | LOCO vote AUROC | same-centre@10 (base) | same-scanner@10 (base) | vote k per fold |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for k, r in R["patients"].items():
    t, D, kr = k.split("|")
    L.append(f"| {t} | {D[1:]} | {kr[1:]} | {fmt(r['p@10_cspca'])} | {f3(r['agree@10'])} | {f3(r['gg_agree@10'])} | "
             f"{fmt(r['vote_auroc'])} | {f3(r['loco_p@10_cspca'])} | {fmt(r['loco_vote_auroc'])} | "
             f"{f3(r['same_centre'])} ({f3(r['base_centre'])}) | {f3(r['same_scanner'])} ({f3(r['base_scanner'])}) | "
             f"{r['k_vote_per_fold']} |")
if B:
    L += ["", "## T7 (native grid, pooled, paired bootstrap vs best_sota)", "",
          "| run | PI-CAI | AP | AUROC | Δ PI-CAI | Δ AP | Δ AUROC |", "|---|---|---|---|---|---|---|"]
    for n, r in B.items():
        c = r["cv_pooled"]
        cell = lambda m: f"{c[m]['diff_vs_best_sota']:+.3f} [{c[m]['diff_ci95'][0]:+.3f}, {c[m]['diff_ci95'][1]:+.3f}]"
        L.append(f"| {n} | {c['picai_score']['value']:.3f} | {c['lesion_ap']['value']:.3f} | "
                 f"{c['patient_auroc']['value']:.3f} | {cell('picai_score')} | {cell('lesion_ap')} | {cell('patient_auroc')} |")
open(os.path.join(a.out, "summary.md"), "a").write("\n".join(L) + "\n")
json.dump(out, open(os.path.join(a.out, "summary_round2.json"), "w"), indent=1, default=float)
print("\n".join(L[:22]))
