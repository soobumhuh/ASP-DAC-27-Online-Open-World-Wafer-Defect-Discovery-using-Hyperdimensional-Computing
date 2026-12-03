# Hypervector database retrieval benchmark (store v1 features, out-of-fold)

One fixed benchmark: outer fold f queries vs the other folds' database items (best_sota candidates of the nested models + GT lesions), same patient excluded, every encoder fitted on the database side without labels, no label-trained heads. Lever settings chosen per outer fold by leave-one-database-fold-out (selection = mean of grade-class mAP and other-centre-only grade-class mAP). Grade classes: 0 benign / false-positive candidate, 1 non-csPCa region of an ISUP-1 exam, 2 ISUP 2, 3 ISUP >= 3. 467 GT-lesion queries; patient-level bootstrap. CPU only (~10 min per fold).

## Lesion -> lesion

| configuration | grade mAP | other-centre grade mAP | grade p@10 | csPCa mAP | ISUP Spearman | same-centre@10 (base 0.41) | ms / query* | Δ grade mAP vs content+record [95% CI] |
|---|---|---|---|---|---|---|---|---|
| record only | 0.241 | 0.235 | 0.348 | 0.450 | 0.262 | 0.523 | 12.8 | -0.043 [-0.051, -0.036] |
| nnU-Net content (A1, random projection) | 0.264 | 0.255 | 0.300 | 0.502 | 0.239 | 0.516 | 13.5 | -0.020 [-0.023, -0.017] |
| A1 content + record (store v1) | 0.284 | 0.276 | 0.358 | 0.535 | 0.268 | 0.566 | 13.0 | - |
| ResNet content | 0.182 | 0.179 | 0.311 | 0.342 | 0.241 | 0.674 | 16.1 | -0.102 [-0.110, -0.093] |
| ResNet content + record | 0.228 | 0.222 | 0.378 | 0.422 | 0.291 | 0.637 | 14.9 | -0.056 [-0.064, -0.049] |
| (a) tuned content / record weight | 0.284 | 0.276 | 0.361 | 0.535 | 0.279 | 0.567 | 13.4 | +0.000 [-0.000, +0.001] |
| (b) zone / size-band preference | 0.284 | 0.276 | 0.358 | 0.535 | 0.268 | 0.566 | 13.3 | +0.000 [+0.000, +0.000] |
| (c) re-rank top 100, float cosine | 0.285 | 0.276 | 0.367 | 0.537 | 0.247 | 0.579 | 13.3 | +0.001 [+0.001, +0.001] |
| (c) re-rank top 100, patch-cell sets | 0.285 | 0.276 | 0.373 | 0.535 | 0.295 | 0.634 | 13.4 | +0.001 [+0.000, +0.001] |
| (d) multi-vector cells blended in | 0.285 | 0.276 | 0.362 | 0.538 | 0.269 | 0.612 | 13.7 | +0.001 [+0.001, +0.002] |
| (e) query expansion | 0.296 | 0.287 | 0.367 | 0.557 | 0.292 | 0.558 | 13.9 | +0.012 [+0.010, +0.015] |
| (f) PCA whitening | 0.239 | 0.232 | 0.359 | 0.447 | 0.316 | 0.567 | 16.4 | -0.045 [-0.052, -0.038] |
| v2 combined (chosen levers per fold) | 0.298 | 0.289 | 0.374 | 0.561 | 0.232 | 0.577 | 14.1 | +0.014 [+0.012, +0.017] |

*Per-query time of this research harness incl. encoding (not the store's search time, which is 0.6 ms for regions). Recall@10 of the binary content+record search vs the same float search: 0.551.

## Patient -> patient (top-1 candidate content + record)

| configuration | csPCa p@10 | csPCa mAP | grade-group p@10 | grade-group mAP | Δ GG mAP vs A1+record |
|---|---|---|---|---|---|
| record | 0.515 | 0.427 | 0.629 | 0.595 | -0.028 [-0.032, -0.025] |
| a1+record | 0.555 | 0.492 | 0.646 | 0.623 | - |
| weighted | 0.554 | 0.492 | 0.646 | 0.623 | -0.000 [-0.001, +0.000] |
| pca | 0.528 | 0.425 | 0.635 | 0.594 | -0.029 [-0.032, -0.025] |
| +gland | 0.548 | 0.457 | 0.644 | 0.614 | -0.009 [-0.011, -0.008] |

## Patch -> patch (detection-free grid, ResNet, label-free)

Queries: 5386 lesion patches (>= 50% lesion) of the held-out fold; database: all other-fold grid patches (lesion base rate 0.035).

| configuration | lesion-patch p@10 | same-centre@10 | Δ vs random projection |
|---|---|---|---|
| simhash | 0.332 | 0.613 | - |
| pca | 0.221 | 0.508 | -0.111 [-0.127, -0.094] |
| pca+qe5 | 0.252 | 0.520 | -0.080 [-0.094, -0.064] |

## What helped

- Query expansion (majority of the query and its 10 nearest neighbours, then search again) is the only lever with a clear gain: grade mAP +0.012 [+0.010, +0.015], other-centre mAP +0.012, csPCa mAP +0.022 [+0.018, +0.026]. Cost: 0 extra bytes per item, one extra search per query (~0.6 ms in the store).
- The combined v2 (query expansion + light multi-vector blend + float re-rank, chosen per fold) adds a little more (+0.014 grade mAP, +0.026 csPCa mAP) but needs ~30 cell vectors per region (~4 KB extra per region) and a float re-rank; most of its gain is the query expansion.
- No effect: tuned content / record weight (inner folds pick ~0.5, i.e. the default), zone / size preference (inner folds pick none), re-ranking alone (+0.001), multi-vector cells (+0.001; and the cell sets raise the same-centre share to 0.61-0.63).
- Worse: PCA whitening (-0.045 lesion mAP, -0.11 lesion-patch p@10) - whitening amplifies low-variance noise directions before the random projection.
- Content (nnU-Net features) carries most of the retrieval signal; ResNet content is much weaker and more centre-bound (same-centre 0.67).

## Proposal (store v1 unchanged)

v2 retrieval config = A1 content + record (as v1) + query expansion k = 10 at query time. No new stored data; cheap. The larger gains must come from better region features: the same benchmark re-runs on the 1,000-epoch detector's features once training finishes (hvdb_nnunet_features.py --mode outer --results <Dataset505 folder> --tag nnunet505, then hvdb_retr.py run --feat /data/hvdb/items/nnunet505_fold{f}.npy).

Caveats: A1 features come from the detector of each outer fold, which was trained on the database folds' labels (A1 convention); ResNet rows are label-free. The ISUP-1 class is a proxy. Grade-class mAP is low in absolute terms because most database items are benign / false-positive candidates.
