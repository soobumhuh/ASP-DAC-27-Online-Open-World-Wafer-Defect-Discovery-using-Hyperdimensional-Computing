#!/usr/bin/env python3
"""Store v2 candidate (new 1,000-epoch focal+CE nnU-Net detector content, Dataset505) vs store v1 encoder family
(250-epoch CE detector content, A1) on the fixed, strictly out-of-fold retrieval benchmark and Round 11 metrics.

Both runs use the same queries / database items per outer fold (query fold f is held out of detector f's training
in both Dataset503 and Dataset505; splits verified identical), so every difference is paired per query and
bootstrapped over patients (1,000 resamples).

Decision rule (fixed before looking at the v2 numbers): v2 wins if, for the headline configuration (v2_combined, each
run's levers chosen on its own inner folds), the paired Δ lesion grade mAP has a 95% CI above 0 AND none of other-centre
grade mAP, csPCa mAP, patient neighbour-vote AUROC is significantly worse (CI entirely below 0).

  python scripts/hvdb_v2_compare.py --v1 /data/hvdb/retr_v1b --v2 /data/hvdb/retr_v2 \
      --m1 /data/hvdb/metrics_v1b --m2 /data/hvdb/metrics_v2 --out results/hvdb/v2/compare.json
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mri_hdc import hvdb as H  # noqa: E402

LES = ("ap_grade", "xc_ap_grade", "p10_grade", "xc_p10_grade", "ap_cspca", "xc_ap_cspca", "p10_cspca", "same_centre")


def load(d):
    R = [pickle.load(open(f"{d}/res_f{f}.pkl", "rb")) for f in range(5)]
    les = {n: {k: np.concatenate([r["per"][n][k] for r in R]) for k in R[0]["per"][n]} for n in R[0]["per"]}
    pat = {n: {k: np.concatenate([r["patient"][n][k] for r in R]) for k in R[0]["patient"][n]} for n in R[0]["patient"]}
    return les, pat, [r["chosen"] for r in R]


def boot_pair(g, a, b, fn=np.nanmean):
    return {"v1": H.bootstrap(g, lambda i: fn(a[i])), "v2": H.bootstrap(g, lambda i: fn(b[i])),
            "delta_v2_minus_v1": H.bootstrap(g, lambda i: fn(b[i]) - fn(a[i]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", required=True)
    ap.add_argument("--v2", required=True)
    ap.add_argument("--m1", required=True)
    ap.add_argument("--m2", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    L1, P1, C1 = load(a.v1)
    L2, P2, C2 = load(a.v2)
    out = {"chosen_v1": C1, "chosen_v2": C2, "lesion": {}, "patient": {}, "metrics_A": {}}
    for n in L1:
        x1, x2 = L1[n], L2[n]
        assert np.array_equal(x1["pid"], x2["pid"]), n
        out["lesion"][n] = {m: boot_pair(x1["pid"], x1[m], x2[m]) for m in LES}
        out["lesion"][n]["spearman_isup"] = {
            "v1": H.bootstrap(x1["pid"], lambda i: H.spearman(x1["isup_q"][i], x1["nbr_isup"][i])),
            "v2": H.bootstrap(x1["pid"], lambda i: H.spearman(x2["isup_q"][i], x2["nbr_isup"][i])),
            "delta_v2_minus_v1": H.bootstrap(x1["pid"], lambda i: H.spearman(x2["isup_q"][i], x2["nbr_isup"][i])
                                             - H.spearman(x1["isup_q"][i], x1["nbr_isup"][i]))}
    for n in P1:
        x1, x2 = P1[n], P2[n]
        assert np.array_equal(x1["pid"], x2["pid"]) and np.array_equal(x1["y"], x2["y"]), n
        o = {m: boot_pair(x1["pid_pos"], x1[m], x2[m]) for m in ("p10_cspca", "ap_cspca")}
        o.update({m: boot_pair(x1["pid"], x1[m], x2[m]) for m in ("p10_gg", "ap_gg")})
        y = x1["y"]
        o["vote20_auroc"] = {"v1": H.bootstrap(x1["pid"], lambda i: roc_auc_score(y[i], x1["vote20"][i])),
                             "v2": H.bootstrap(x1["pid"], lambda i: roc_auc_score(y[i], x2["vote20"][i])),
                             "delta_v2_minus_v1": H.bootstrap(x1["pid"], lambda i: roc_auc_score(y[i], x2["vote20"][i])
                                                              - roc_auc_score(y[i], x1["vote20"][i]))}
        out["patient"][n] = o
    M1 = pickle.load(open(f"{a.m1}/A_retrieval_perquery.pkl", "rb"))
    M2 = pickle.load(open(f"{a.m2}/A_retrieval_perquery.pkl", "rb"))
    nanmean_inf = lambda v: np.nanmean(np.where(np.isinf(v), np.nan, v))  # noqa: E731
    for n in M1:
        g = M1[n]["pid"]
        assert np.array_equal(g, M2[n]["pid"])
        out["metrics_A"][n] = {k: (boot_pair(g, M1[n][k], M2[n][k], nanmean_inf) if "chance" not in k else
                                   {"chance": H.bootstrap(g, lambda i: np.nanmean(M1[n][k][i]))})
                               for k in M1[n] if k != "pid"}
    h = out["lesion"]["v2_combined"]
    sig_lo = lambda d: d["delta_v2_minus_v1"][1] > 0  # noqa: E731
    sig_worse = lambda d: d["delta_v2_minus_v1"][2] < 0  # noqa: E731
    worse = [k for k, d in (("xc_ap_grade", h["xc_ap_grade"]), ("ap_cspca", h["ap_cspca"]),
                            ("patient_vote20_auroc", out["patient"]["a1+record"]["vote20_auroc"])) if sig_worse(d)]
    out["decision"] = {"headline_delta_ap_grade": h["ap_grade"]["delta_v2_minus_v1"],
                       "primary_significant": bool(sig_lo(h["ap_grade"])), "significantly_worse": worse,
                       "v2_wins": bool(sig_lo(h["ap_grade"]) and not worse)}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print(json.dumps(out["decision"], default=float))
    for n in ("a1+record", "v2_combined"):
        for m in ("ap_grade", "xc_ap_grade", "ap_cspca", "p10_grade"):
            d = out["lesion"][n][m]
            print(f"{n:12s} {m:12s} v1 {d['v1'][0]:.3f} v2 {d['v2'][0]:.3f} Δ {d['delta_v2_minus_v1'][0]:+.3f} "
                  f"[{d['delta_v2_minus_v1'][1]:+.3f}, {d['delta_v2_minus_v1'][2]:+.3f}]")
    for n, o in out["patient"].items():
        d = o["vote20_auroc"]
        print(f"patient {n:10s} vote AUROC v1 {d['v1'][0]:.3f} v2 {d['v2'][0]:.3f} Δ {d['delta_v2_minus_v1'][0]:+.3f} "
              f"[{d['delta_v2_minus_v1'][1]:+.3f}, {d['delta_v2_minus_v1'][2]:+.3f}]")


if __name__ == "__main__":
    main()
