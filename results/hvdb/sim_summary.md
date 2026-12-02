# Similarity-trained image hypervector (projection head on frozen features)

Head: standardised input -> Linear 512 -> GELU -> Linear 2048 -> tanh (training) / sign (evaluation). Supervised contrastive loss over ordinal region classes (benign/FP < non-csPCa region in an ISUP-1 exam < ISUP 2 < ISUP >= 3; ordinal-weighted negatives). Variants: plain, centre-balanced batches with cross-centre positives, plus gradient-reversal centre head (lambda 0.3 / 1.0); inputs A1 (nnU-Net detector features) or A1 + per-channel ResNet; 20 / 60 epochs. Per outer fold the configuration was chosen by leave-one-database-fold-out inside the training folds (16 configurations), then fixed; the head is trained on the training folds' items only. Baseline = random-projection SimHash of the same A1 features (and + record), identical items. CPU only (~25 min training, no GPU).

Chosen per fold: fold 0: supcon, A1+R, 60 ep; fold 1: xcentre+grl, A1, 20 ep, lambda 0.3; fold 2: xcentre+grl, A1+R, 60 ep, lambda 1.0; fold 3: xcentre+grl, A1+R, 60 ep, lambda 0.3; fold 4: supcon, A1+R, 60 ep

## 1-2. Lesion retrieval, out-of-fold (GT-lesion queries vs database GT + candidates of other folds)

| vector | p@10 | mAP | ISUP Spearman | same-centre@10 (base 0.41) | cross-centre-only mAP |
|---|---|---|---|---|---|
| sim | 0.643 [0.598, 0.688] | 0.651 [0.614, 0.690] | 0.224 [0.134, 0.315] | 0.418 [0.396, 0.441] | 0.649 [0.611, 0.687] |
| simhash | 0.567 [0.534, 0.598] | 0.519 [0.501, 0.537] | 0.247 [0.150, 0.333] | 0.518 [0.493, 0.540] | 0.499 [0.481, 0.517] |
| sim+record | 0.653 [0.609, 0.697] | 0.651 [0.614, 0.689] | 0.227 [0.135, 0.316] | 0.516 [0.493, 0.540] | 0.647 [0.611, 0.686] |
| simhash+record | 0.664 [0.635, 0.696] | 0.548 [0.530, 0.567] | 0.279 [0.185, 0.365] | 0.568 [0.546, 0.591] | 0.527 [0.509, 0.545] |
| Δ sim − simhash | +0.076 [+0.040, +0.112] | +0.131 [+0.102, +0.161] | -0.022 [-0.094, +0.045] | -0.100 [-0.126, -0.073] | +0.150 [+0.119, +0.180] |
| Δ sim+record − simhash+record | -0.012 [-0.048, +0.022] | +0.102 [+0.073, +0.131] | -0.052 [-0.121, +0.017] | -0.052 [-0.071, -0.034] | +0.120 [+0.091, +0.149] |

Binarising cost (sim): float head output (cosine) p@10 0.639 [0.597, 0.683], mAP 0.616 [0.580, 0.656]; bits − float mAP +0.034 [+0.025, +0.046] (the sign vectors are not worse).

## 3. Head-level leave-one-centre-out

Features: nnunetL (Dataset504 detector trained without the held-out centre); configuration fixed to the CV modal choice {'epochs': 60, 'inp': 'A1+R', 'lam': 0.0, 'variant': 'supcon'}.

| vector | mAP | p@10 | PCNN mAP | RUMC mAP | ZGT mAP |
|---|---|---|---|---|---|
| sim | 0.518 [0.481, 0.555] | 0.484 [0.439, 0.529] | 0.515 | 0.502 | 0.573 |
| simhash | 0.473 [0.454, 0.493] | 0.445 [0.417, 0.476] | 0.399 | 0.494 | 0.509 |
| sim+record | 0.519 [0.481, 0.556] | 0.484 [0.438, 0.528] | 0.512 | 0.502 | 0.579 |
| simhash+record | 0.505 [0.487, 0.525] | 0.522 [0.494, 0.553] | 0.443 | 0.523 | 0.536 |
| Δ sim − simhash | +0.045 [+0.013, +0.075] | | | | |
| Δ sim+record − simhash+record | +0.013 [-0.018, +0.043] | | | | |

## 4. External patients (candidates scored by 40-NN TP vote against the PI-CAI database, fold-0 head, A1-only input)

| set | n (pos) | sim | simhash | sim+record | simhash+record | Δ sim − simhash | store v1 | best_sota |
|---|---|---|---|---|---|---|---|---|
| p158 | 158 (101) | 0.618 | 0.779 | 0.711 | 0.819 | -0.160 [-0.238, -0.078] | 0.782 | 0.832 |
| liss | 28 (17) | 0.655 | 0.682 | 0.652 | 0.727 | -0.027 [-0.193, +0.150] | 0.639 | 0.786 |

## 5. T7: candidates scored only from database neighbours' labels (official picai_eval, native grid, pooled)

| run | PI-CAI | AP | AUROC | Δ PI-CAI vs best_sota |
|---|---|---|---|---|
| best_sota | 0.655 | 0.474 | 0.837 | +0.000 [+0.000, +0.000] |
| sim+record | 0.562 | 0.325 | 0.800 | -0.093 [-0.121, -0.066] |
| simhash+record | 0.670 | 0.493 | 0.848 | +0.015 [-0.003, +0.034] |

## Verdict

- Lesion-to-lesion similarity: the trained vector is clearly better than random projection out-of-fold (mAP +0.13, cross-centre mAP +0.15) and is centre-blind (same-centre share at the base rate); the gain survives head-level leave-one-centre-out (+0.045 mAP, smaller). Grade ordering (Spearman) does not improve.
- Candidate scoring and transfer: it hurts. Scoring candidates from neighbours drops PI-CAI to 0.562 (best_sota 0.655), and external patient AUROC falls on Prostate158 (0.618 vs 0.779) and does not help on Liss. The inner-fold T7 scores were ~0.82, far above the test folds: the head separates its own training regions by label almost perfectly, so a database made of those same regions is over-clustered and new candidates do not land in the right clusters.
- Not adopted. Store v1 is unchanged. Proposal (not switched on): keep the head as an optional lesion-similarity field (enc-v2 'sim') for 'find similar lesions' queries only, with database items embedded by a head that did not train on them (cross-fitting or a held-out reference set), and stronger regularisation, before any scoring use.

Caveats: ISUP-1 class is a proxy (PI-CAI has no ISUP-1 outlines); n of GT queries 467; external sets small (Liss n = 28); A1 features of the CV come from per-fold detectors (A1 convention).

Gallery (private artifact): https://claude.ai/artifact/XKd5qGLGzmyRM9AUmcubdE

---

# Round 9: cross-fitted database embeddings + regularisation

Pre-specified: A1 input only; inside each outer training set one head per database fold, trained on the other database folds with identical initial weights and batch order; a database item is embedded by the head that left its fold out, queries / validation / external exams by the mean of the heads' pre-sign outputs. Regularisation searched on inner folds only (13 configurations: weight decay, dropout, MLP vs linear head, epochs, soft ordinal positives, feature noise, half trained / half random-projection bits, plain vs cross-centre positives); inner metric = mean of cross-centre GT-lesion mAP and candidate-scoring AP (20-NN vote) on the held-out inner fold. Prostate158 and Liss were not used for any choice. CPU only (~15 min training).

Chosen in every fold: linear head, dropout 0.3, feature noise 0.2, 10 epochs, half trained / half random-projection bits (soft positives in 3 folds, cross-centre positives in 2). The inner search picked the most regularised setting, closest to random projection.

| test (out-of-fold) | random projection | Round 8 head | Round 9 cross-fit | Δ Round 9 − random [95% CI] |
|---|---|---|---|---|
| lesion mAP | 0.519 | 0.651 | 0.542 | +0.022 [+0.016, +0.030] |
| lesion p@10 | 0.567 | 0.643 | 0.583 | +0.016 [+0.005, +0.028] |
| cross-centre-only mAP | 0.499 | 0.649 | 0.525 | +0.026 [+0.019, +0.033] |
| same-centre share of 10 neighbours (base 0.41) | 0.518 | 0.418 | 0.527 | +0.008 [-0.006, +0.023] |
| grade Spearman | 0.247 | 0.224 | 0.254 | |
| head-level LOCO mAP | 0.473 | 0.518 | 0.459 | -0.013 [-0.019, -0.008] |
| T7 PI-CAI from neighbours (+record; best_sota 0.655) | 0.670 | 0.562 | 0.666 | -0.004 [-0.011, +0.003] |
| Prostate158 patient AUROC (image vector only) | 0.779 | 0.618 | 0.788 | +0.010 [-0.015, +0.033] |
| Prostate158, + record | 0.819 | 0.711 | 0.822 | +0.003 [-0.021, +0.025] |
| Liss patient AUROC (n 28; image vector only) | 0.682 | 0.655 | 0.660 | -0.021 [-0.152, +0.103] |
| Liss, + record | 0.727 | 0.652 | 0.738 | +0.011 [-0.071, +0.078] |

Verdict: cross-fitting plus regularisation removes the damage (scoring and external transfer are back at the random-projection level: T7 0.666 vs 0.670, Prostate158 0.788 vs 0.779) but also removes most of the benefit: retrieval improves only slightly (mAP +0.022, cross-centre mAP +0.026), the centre-blindness is gone, and head-level LOCO retrieval is slightly worse (-0.013). The inner search chose the setting closest to random projection, i.e. on this data the grade-trained part does not generalise to new regions beyond what generic features give. Not proposed as enc-v2: the gain is too small and does not hold across centres. Recommended use: two separate fields - random projection (store v1) for scoring and search, the Round-8 head only as an optional 'similar lesions' lookup with its limits stated. Store v1 unchanged.
