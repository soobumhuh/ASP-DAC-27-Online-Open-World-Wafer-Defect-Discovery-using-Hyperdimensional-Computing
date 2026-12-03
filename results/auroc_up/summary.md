# Raising PI-CAI patient AUROC without new data (mri-auroc-up)

All scores out-of-fold over the 5 PI-CAI folds (1,500 exams, 425 csPCa); paired patient-cluster bootstrap (2,000).

## A1. PSA density fill-in

Our out-of-fold gland segmenter volume vs marksheet volume: Spearman 0.91, median ratio 1.00 (IQR 0.86-1.15), n 1473. PSAD coverage 1049 -> 1467 exams (399 from PSA / marksheet volume, 19 from PSA / our volume).

| model | AUROC before | after fill-in | Δ [95% CI] |
|---|---|---|---|
| best_sota (clinical record used marksheet PSAD only; merge weight fixed at its CV choice 0.25; reproduces 0.8356) | 0.8356 | 0.8337 | -0.002 [-0.006, +0.003] |
| AUROC-track single HDC record f4 (already derived PSAD from marksheet volume; only 19 exams change) | 0.8558 | 0.8573 | +0.001 [-0.003, +0.006] |

No gain: PSA, prostate volume and age are already record fields, so PSAD adds little.

## A2. AI + radiologist decision support (separate from AI-only results)

PI-RADS = maximum lesion PI-RADS per exam from the marksheet (present for all 1,500 exams; no missing values). PI-RADS is never an input to the hypervector model. ai_fusion = equal-weight rank mean of best_sota, the single HDC record, the nnU-Net detector and the Triad probe (no tuned weights). The stacks are nested logistic regressions (weights and C chosen on the training folds only).

| score | AUROC | Δ vs best_sota | Δ vs ai_fusion | Δ vs PI-RADS alone |
|---|---|---|---|---|
| PI-RADS alone | 0.861 | +0.025 [+0.002, +0.048] | -0.004 [-0.024, +0.016] | - |
| best_sota | 0.836 | - | -0.029 [-0.042, -0.016] | -0.025 [-0.048, -0.002] |
| record | 0.856 | +0.020 [+0.003, +0.036] | -0.009 [-0.017, -0.001] | -0.005 [-0.025, +0.015] |
| nnunet | 0.806 | -0.030 [-0.053, -0.008] | -0.059 [-0.073, -0.045] | -0.055 [-0.078, -0.030] |
| triad | 0.807 | -0.029 [-0.051, -0.007] | -0.058 [-0.075, -0.042] | -0.054 [-0.078, -0.031] |
| ai_fusion | 0.865 | +0.029 [+0.016, +0.042] | - | +0.004 [-0.016, +0.024] |
| rank(best_sota, PI-RADS) | 0.887 | +0.051 [+0.038, +0.064] | +0.022 [+0.010, +0.034] | +0.026 [+0.015, +0.037] |
| rank(ai_fusion, PI-RADS) | 0.898 | +0.062 [+0.046, +0.079] | +0.033 [+0.022, +0.043] | +0.037 [+0.027, +0.047] |
| stack(AI members) | 0.849 | +0.013 [-0.001, +0.026] | -0.016 [-0.024, -0.009] | -0.012 [-0.033, +0.009] |
| stack(AI members + PI-RADS) | 0.895 | +0.059 [+0.044, +0.076] | +0.030 [+0.020, +0.041] | +0.034 [+0.024, +0.045] |

Reading: AI-only, the fixed 4-way rank fusion stays the best (0.865). Adding the radiologist's PI-RADS gives 0.898 (rank mean with the AI fusion; +0.037 [+0.027, +0.047] over PI-RADS alone, +0.033 over AI alone); the nested stack reaches 0.895. This is an AI + radiologist number (PI-RADS is available before biopsy in practice) and is not comparable with AI-only results. Caveat: PI-CAI's PI-RADS are the original clinical reads; the exams were selected for the challenge.

## B. Stronger nnU-Net detector (running)

Dataset505 (PI-CAI data, 5 official folds), nnUNetTrainerFocalCE_1000epochs (0.5 CE + 0.5 focal, deep supervision; Dice dropped because it saturated the softmax in this project's Dataset503 run), 1 seed per fold, all 5 folds in parallel on GPU 3 (~95 s/epoch, ~26 h wall). Results follow in a later commit.
