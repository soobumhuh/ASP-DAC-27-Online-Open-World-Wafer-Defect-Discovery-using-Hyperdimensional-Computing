#!/usr/bin/env python3
"""Post-processing of hvdb_confirm.py: native-grid picai_eval of every configuration (stage 'merged'), the tuned-weight
variant (same native lesion results, case score swapped for 'merged_tuned'), paired bootstrap vs best_sota (pooled and
fold 0; bootstrap_ci.py), LOCO comparison, and the summary section appended to results/hvdb/summary.md.

  python scripts/hvdb_confirm_post.py --dir /data/hvdb/confirm
"""
import argparse
import glob
import json
import os
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="/data/hvdb/confirm")
ap.add_argument("--best", default="/data/sota/base/native_cases_hknn.pkl")
ap.add_argument("--best-loco", default="/data/sota/base/loco_native_best_sota.json")
ap.add_argument("--summary", default="results/hvdb/summary.md")
ap.add_argument("--n", type=int, default=1000)
a = ap.parse_args()
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
nat = os.path.join(a.dir, "native")
os.makedirs(nat, exist_ok=True)
cases = sorted(glob.glob(os.path.join(a.dir, "cases_*.pkl")))


def run(p):
    tag = os.path.basename(p)[6:-4]
    out = os.path.join(nat, f"{tag}.json")
    if not os.path.exists(out):
        subprocess.run([sys.executable, os.path.join(R, "scripts", "native_eval.py"), "--config",
                        os.path.join(R, "configs/sota/best_sota.yaml"), "--cases", p, "--stage", "merged", "--out", out,
                        "--save-cases", os.path.join(nat, f"cases_{tag}.pkl"), "--workers", "10"],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=R)
    # tuned clinical weight: same native lesion results, case score of 'merged_tuned'
    K = pickle.load(open(p, "rb"))
    KN = pickle.load(open(os.path.join(nat, f"cases_{tag}.pkl"), "rb"))
    tuned = {}
    for (st, f), v in KN.items():
        cp = {}
        for k in v["case_pred"]:
            s = int(k.split("_")[1])
            cp[k] = K[("merged_tuned", f)]["case_pred"][s]
        tuned[("merged_tuned", f)] = {**v, "case_pred": cp}
    pickle.dump({**KN, **tuned}, open(os.path.join(nat, f"cases_{tag}.pkl"), "wb"))
    return tag


with ThreadPoolExecutor(3) as ex:
    tags = list(ex.map(run, cases))
runs = [f"best_sota={a.best}:merged"]
for t in tags:
    for st in ("merged", "merged_tuned"):
        runs.append(f"{t}{'_w' if st == 'merged_tuned' else ''}={os.path.join(nat, f'cases_{t}.pkl')}:{st}")
bp = os.path.join(a.dir, "boot.json")
subprocess.run([sys.executable, os.path.join(R, "scripts", "bootstrap_ci.py"), "--runs", *runs, "--ref", "best_sota",
                "--n", str(a.n), "--out", bp], check=True, cwd=R, stdout=subprocess.DEVNULL)
B = json.load(open(bp))
C = json.load(open(os.path.join(a.dir, "confirm.json")))
W = json.load(open(os.path.join(a.dir, "merge_weights.json")))
L = ["", "---", "", "# Round 4: confirmation of content_A1+record (CPU only, cached A1 features)", "",
     "Five random-projection seeds of the content encoder at D = 2,048 and three at D = 4,096 (record encoder fixed), "
     "a seed ensemble (mean of the per-seed neighbour scores), the clinical merge weight re-tuned inside the nested CV "
     "(leave-one-database-fold-out, grid 0-2; '_w' rows) instead of the fixed 0.25, fold 0 alone, and a database-level "
     "leave-one-centre-out T7 (query exams scored only against database items from other centres; detector / maps "
     "still the CV ones). Paired bootstrap vs best_sota over exams (1,000 draws).", ""]
L += ["## Per configuration", "",
      "| run | T1 mAP | T3 vote AUROC (Δ) | T7 PI-CAI pooled (Δ [95% CI], P(better)) | AP | AUROC | fold 0 PI-CAI (Δ [95% CI]) | w per fold |",
      "|---|---|---|---|---|---|---|---|"]
rows = {}
for n, r in B.items():
    if n == "best_sota":
        continue
    c, f0 = r["cv_pooled"], r.get("fold0")
    base = n[:-2] if n.endswith("_w") else n
    key = None
    for k in C:
        t, D, s = k.split("|")
        if base == f"{t}_{D[1:]}_{s[1:]}":
            key = k
    cm = C.get(key, {})
    d = lambda m, part=c: f"{part[m]['diff_vs_best_sota']:+.3f} [{part[m]['diff_ci95'][0]:+.3f}, {part[m]['diff_ci95'][1]:+.3f}]"
    wl = W.get(base, {})
    ws = [wl[str(f)]["w"] if str(f) in wl else wl.get(f, {}).get("w") for f in range(5)] if n.endswith("_w") else "0.25"
    rows[n] = {"picai": c["picai_score"]["value"], "ap": c["lesion_ap"]["value"], "auroc": c["patient_auroc"]["value"],
               "d_picai": c["picai_score"]["diff_vs_best_sota"], "p_better": c["picai_score"]["p_better"],
               "fold0": f0["picai_score"]["value"] if f0 else None, "d_fold0": f0["picai_score"]["diff_vs_best_sota"] if f0 else None}
    L.append(f"| {n} | {cm['T1_mAP'][0]:.3f} | {cm['T3_vote_auroc']:.3f} ({cm['T3_diff_vs_best_sota'][0]:+.3f})" if cm else f"| {n} | - | -")
    L[-1] += (f" | {c['picai_score']['value']:.3f} ({d('picai_score')}, {c['picai_score']['p_better']:.2f}) | "
              f"{c['lesion_ap']['value']:.3f} | {c['patient_auroc']['value']:.3f} | "
              + (f"{f0['picai_score']['value']:.3f} ({d('picai_score', f0)})" if f0 else "-") + f" | {ws} |")
bsf = B["best_sota"]
L += ["", f"best_sota: pooled PI-CAI {bsf['cv_pooled']['picai_score']['value']:.3f}, AP {bsf['cv_pooled']['lesion_ap']['value']:.3f}, "
      f"AUROC {bsf['cv_pooled']['patient_auroc']['value']:.3f}; fold 0 PI-CAI {bsf['fold0']['picai_score']['value']:.3f}.", ""]
# seed spread
L += ["## Seed spread (fixed w = 0.25)", "", "| item | D | n seeds | T7 PI-CAI mean ± sd [min, max] | AP mean ± sd | AUROC mean ± sd | Δ PI-CAI mean | seeds with Δ CI > 0 | T1 mAP mean ± sd | T3 AUROC mean ± sd |",
      "|---|---|---|---|---|---|---|---|---|---|"]
spread = {}
for t in ("content_A1+record", "content_A1_pc+record"):
    for D in (2048, 4096):
        ns = [n for n in B if n.startswith(f"{t}_{D}_") and not n.endswith("_w") and not n.endswith("_ens")]
        if not ns:
            continue
        g = lambda m: np.array([B[n]["cv_pooled"][m]["value"] for n in ns])
        dd = np.array([B[n]["cv_pooled"]["picai_score"]["diff_vs_best_sota"] for n in ns])
        sig = sum(B[n]["cv_pooled"]["picai_score"]["diff_ci95"][0] > 0 for n in ns)
        cm = [C[k] for k in C if k.startswith(f"{t}|D{D}|")]
        t1 = np.array([x["T1_mAP"][0] for x in cm])
        t3 = np.array([x["T3_vote_auroc"] for x in cm])
        spread[f"{t}|D{D}"] = {"picai": g("picai_score").tolist(), "ap": g("lesion_ap").tolist(), "auroc": g("patient_auroc").tolist(),
                               "d_picai": dd.tolist(), "n_sig": int(sig)}
        L.append(f"| {t} | {D} | {len(ns)} | {g('picai_score').mean():.3f} ± {g('picai_score').std():.3f} "
                 f"[{g('picai_score').min():.3f}, {g('picai_score').max():.3f}] | {g('lesion_ap').mean():.3f} ± {g('lesion_ap').std():.3f} | "
                 f"{g('patient_auroc').mean():.3f} ± {g('patient_auroc').std():.3f} | {dd.mean():+.3f} | {sig}/{len(ns)} | "
                 f"{t1.mean():.3f} ± {t1.std():.3f} | {t3.mean():.3f} ± {t3.std():.3f} |")
# LOCO
bl = json.load(open(a.best_loco))
L += ["", "## Leave-one-centre-out", "",
      f"best_sota model-level LOCO (pipeline retrained without the centre), native pooled PI-CAI "
      f"{bl.get('native_pooled', {}).get('picai_score', float('nan')):.3f} (fold mean "
      f"{bl['native']['picai_score'][0]:.3f}). Database-level LOCO here (not the same design: the nnU-Net detector and "
      "maps were trained on folds that include the query centre's other exams):", "",
      "| run | PI-CAI | AP | AUROC | Δ PI-CAI vs best_sota CV |", "|---|---|---|---|---|"]
for n in B:
    if "loco" in n:
        c = B[n]["cv_pooled"]
        L.append(f"| {n} | {c['picai_score']['value']:.3f} | {c['lesion_ap']['value']:.3f} | {c['patient_auroc']['value']:.3f} | "
                 f"{c['picai_score']['diff_vs_best_sota']:+.3f} [{c['picai_score']['diff_ci95'][0]:+.3f}, {c['picai_score']['diff_ci95'][1]:+.3f}] |")
open(a.summary, "a").write("\n".join(L) + "\n")
json.dump({"rows": rows, "spread": spread, "confirm": C, "merge_weights": W, "boot": B},
          open(os.path.join(os.path.dirname(a.summary), "summary_round4.json"), "w"), indent=1, default=float)
print("\n".join(L))
