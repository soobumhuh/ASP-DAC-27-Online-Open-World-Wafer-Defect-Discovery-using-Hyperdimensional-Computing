# Store v2 candidate: 1,000-epoch focal+CE detector content vs store v1 (out-of-fold, paired)

Run on 2026-12-09, CPU only, without GPUs. Store v1 (/data/hvdb/store/v1) and its Qdrant collections `sohuh_hvdb_v1_*` were not touched: no v1 file was modified, and the point counts are unchanged.

## Protocol

- **Content features.** The decoder stage 3 of the Dataset505 nnU-Net (FocalCE, 1,000 epochs; patient AUROC 0.824 vs 0.806 for the old detector) is region-pooled exactly as for A1. Outer fold f uses detector fold f. The five Dataset505 splits are identical to the HVDB outer folds (verified), so a query exam is never seen by the detector that embeds it. The database items of fold f are embedded by a detector trained on the database folds' labels, the same A1 convention as v1.
- **Baseline ("v1").** The same benchmark is re-run with the v1 encoder family (A1 = the 250-epoch CE detectors), in /data/hvdb/retr_v1b and /data/hvdb/metrics_v1b. Both runs have the same queries, database and lever grid, and each run chooses its own levers on its own inner folds.
- **Benchmark.** The benchmark is the fixed one: 467 GT-lesion queries. Δ = v2 − v1 is paired per query, with a patient-level bootstrap of 1,000 resamples and 95% CIs.
- **Decision rule (fixed before the v2 numbers).** v2 wins if the headline (v2_combined) Δ lesion grade mAP has a CI above 0 and none of other-centre grade mAP, csPCa mAP or patient vote AUROC is significantly worse.
- **Result.** v2 wins (Δ +0.036 [+0.029, +0.044], nothing significantly worse), so I built store v2.

## Lesion → lesion (headline)

| configuration | grade mAP v1 → v2 | Δ [95% CI] | other-centre grade mAP v1 → v2 | Δ | csPCa mAP v1 → v2 | Δ | grade p@10 v1 → v2 | Δ | same-centre@10 |
|---|---|---|---|---|---|---|---|---|---|
| content only | 0.264 → 0.316 | | 0.255 → 0.309 | | 0.502 → 0.602 | | 0.300 → 0.324 | | 0.516 → 0.512 |
| content + record (store setting) | 0.284 → 0.325 | +0.041 [+0.034, +0.048] | 0.276 → 0.317 | +0.042 [+0.035, +0.049] | 0.535 → 0.614 | +0.080 [+0.068, +0.092] | 0.358 → 0.365 | +0.007 [−0.011, +0.025] | 0.566 → 0.551 |
| + query expansion k 10 | 0.296 → 0.337 | | 0.287 → 0.330 | | 0.557 → 0.638 | | 0.367 → 0.373 | | 0.558 → 0.542 |
| v2_combined (levers per fold) | 0.298 → 0.335 | +0.036 [+0.029, +0.044] | 0.289 → 0.327 | +0.038 [+0.030, +0.046] | 0.561 → 0.634 | +0.073 [+0.060, +0.087] | 0.374 → 0.371 | −0.003 [−0.022, +0.016] | 0.577 → 0.547 (−0.030 [−0.051, −0.010]) |

- **Record-only and ResNet rows.** These are identical in both runs (no detector features), which confirms the pairing is correct.
- **ISUP Spearman.** No change (content + record 0.268 → 0.266).
- **Inner-fold lever choice.** For v2 the inner folds now choose content weight 0.65 in four of five folds (v1: about 0.5). The new content carries more of the signal.
- **Lever gains.** Query expansion still adds about +0.012. Re-rank, multi-vector and zone/size still add about 0, and PCA whitening is still harmful.

## Round 11 ranking metrics (same queries; chance = random draw of k database items)

| metric (content + record) | chance | v1 | v2 | Δ [95% CI] |
|---|---|---|---|---|
| nDCG@10 | | 0.545 | 0.554 | +0.010 [−0.006, +0.027] |
| hit@1 | 0.109 | 0.390 | 0.411 | +0.021 [−0.028, +0.073] |
| hit@5 | 0.439 | 0.816 | 0.754 | **−0.062 [−0.103, −0.024]** |
| hit@10 | 0.684 | 0.880 | 0.850 | −0.030 [−0.060, +0.000] |
| MRR | | 0.561 | 0.559 | −0.002 [−0.037, +0.035] |
| other-centre nDCG@10 | | 0.509 | 0.517 | +0.008 [−0.007, +0.024] |
| other-centre hit@1 | 0.107 | 0.349 | 0.381 | +0.032 [−0.021, +0.082] |
| other-centre hit@5 | 0.432 | 0.777 | 0.702 | **−0.075 [−0.115, −0.032]** |
| other-centre hit@10 | 0.675 | 0.863 | 0.822 | **−0.041 [−0.071, −0.009]** |

Content only (v2 vs v1):
- nDCG@10 is 0.470 → 0.500 (+0.030 [+0.012, +0.049]).
- Other-centre nDCG@10 is 0.441 → 0.478 (+0.038).
- Other-centre MRR is 0.426 → 0.471 (+0.044 [+0.008, +0.081]).
- Other-centre hit@1 is 0.255 → 0.308 (+0.054 [+0.004, +0.105]).

With query expansion:
- hit@1 is 0.375 → 0.428 (+0.054 [+0.004, +0.103]).
- hit@10 is 0.874 → 0.833 (−0.041 [−0.073, −0.011]).

**Reading.** The new content ranks the right grade class higher overall. mAP rises, and so do hit@1 and MRR for content alone. However, the top 5–10 are less often "covered" by at least one same-class item, so the hit@5 and hit@10 losses are real. Every configuration stays far above chance (hit@5 0.75 vs 0.44). The precision-type metrics improve and the coverage-type metrics dip.

## Patient → patient (top-1 candidate content + record + gland)

| metric | v1 | v2 | Δ [95% CI] |
|---|---|---|---|
| csPCa p@10 | 0.555 | 0.578 | +0.024 [+0.005, +0.040] |
| csPCa mAP | 0.492 | 0.530 | +0.038 [+0.029, +0.048] |
| grade-group mAP | 0.623 | 0.641 | +0.018 [+0.015, +0.021] |
| neighbour-vote AUROC (k 20) | 0.834 | 0.825 | −0.008 [−0.024, +0.008] (ns) |
| vote: specificity @90% sens (threshold from other folds) | 0.444 | 0.325 | |
| vote: biopsies avoided @90% sens | 34.3% | 25.4% | |

The vote at 90% sensitivity is worse with v2. The k = 20 vote fraction is coarse (21 levels), so the cross-fold threshold falls on a tie and moves a lot. This is the patient score, not retrieval, and the deployed scorer is still best_sota and the kNN re-scorer, not this vote.

## Patch → patch

The patch benchmark uses label-free ResNet grid patches and is independent of the detector, so it is unchanged. Lesion-patch p@10 is 0.332 and same-centre@10 is 0.613 (results/hvdb/retrieval_patch_benchmark.json).

## Hardware (metrics C, content + record, v2)

- **Vector length.** Grade mAP is 0.318 at 256 bits, 0.324 at 2,048 and 0.325 at 4,096 (v1: 0.273 / 0.284 / 0.284).
- **Bit flips.** 20% bit flips on stored vectors cost 0.004 (v1: 0.004).
- **Float vs binary.** The float cosine reference is 0.327 (binary 0.324). Recall@10 of binary vs float is 0.513 (v1: 0.551).

## Store v2 (/data/hvdb/store/v2, Qdrant `sohuh_hvdb_v2_{regions,patients,patches}`)

- **Front end.** Dataset505 fold 0 (trained on PI-CAI folds 1–4), checkpoint_final, decoder stage 3, mean + core max, 256 dims. CPU feature extraction took about 36 min with 10 processes.
- **Contents.** The same jobs and frozen encoder recipe as v1, with 1,702 patients:
  - 4,165 regions and 376,075 patches;
  - PI-CAI 1,500 exams;
  - Prostate158 158 exams;
  - Liss 44 exams, de-identified and keyed by study code only.
- **Size.** 137 MB on disk.

Sanity is in-sample for PI-CAI folds 1–4 (front-end detector trained on them), the same as v1's sanity:

| | store v1 | store v2 |
|---|---|---|
| region GT-query csPCa p@10 (base 0.217) | 0.690 | 0.725 |
| lesion-patch p@10 (base 0.035) | 0.735 | 0.757 |
| patient vote AUROC img + record | 0.846 | 0.847 |
| patient vote AUROC img + record + clin | 0.853 | 0.857 |
| Prostate158 ingested, vote AUROC vs PI-CAI (n 158) | 0.782 | 0.789 |
| Liss ingested, vote AUROC vs PI-CAI (n 28) | 0.639 | 0.660 |
| Qdrant HNSW + BQ recall@10 / median ms (regions, patches) | 1.0 / 0.88, 2.27 | 1.0 / 0.81, 2.18 |

## Verdict

v2 meets the pre-set rule. Under strict out-of-fold conditions it gives +0.04 lesion grade mAP (also other-centre) and +0.07–0.08 csPCa mAP over the store v1 encoder family. Patient csPCa mAP is +0.04.

The cost is in coverage: hit@5 drops by 0.06–0.08 (other-centre hit@10 −0.04), and the patient vote's 90%-sensitivity operating point is worse. Patient vote AUROC is unchanged within noise.

I built store v2 next to v1, and v1 stays the frozen reference. Which one is the default is the owner's call.

Scripts:
- scripts/hvdb_v2_chain.sh (benchmark chain)
- scripts/hvdb_v2_compare.py (paired comparison)
- scripts/hvdb_store_v2_chain.sh (store build)
- `--front-end v2` / `--feat-dir` / `--prefix` options added to the store scripts, with defaults that keep v1 behaviour

Raw outputs are in results/hvdb/v2/*.json.
