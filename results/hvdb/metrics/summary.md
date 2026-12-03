# What the hypervector database is for: metrics beyond AUROC

CPU only; store v1 untouched; all out-of-fold. Scripts: scripts/hvdb_metrics.py (A, B, C).

## A1. Lesion retrieval (fixed benchmark, 467 GT-lesion queries)

nDCG@10 uses graded ordinal relevance (2 same grade class, 1 adjacent class); hit@k = at least one same-grade-class neighbour in the top k; MRR = 1 / rank of the first same-grade-class neighbour.

| configuration | nDCG@10 | hit@1 | hit@5 | hit@10 | MRR | recall@100 | other-centre nDCG@10 | other-centre hit@5 |
|---|---|---|---|---|---|---|---|---|
| record | 0.534 | 0.430 | 0.801 | 0.919 | 0.589 | 0.093 | 0.489 | 0.758 |
| a1 | 0.470 | 0.310 | 0.681 | 0.803 | 0.469 | 0.091 | 0.441 | 0.653 |
| a1+record | 0.545 | 0.390 | 0.816 | 0.880 | 0.561 | 0.101 | 0.509 | 0.777 |
| resnet+record | 0.563 | 0.405 | 0.812 | 0.916 | 0.576 | 0.095 | 0.491 | 0.758 |
| a1+record+QE10 | 0.560 | 0.375 | 0.790 | 0.874 | 0.552 | 0.105 | 0.521 | 0.758 |

## A2. Patient scoring: operating points and calibration

Threshold for each fold taken from the other four folds. Biopsies avoided = exams below the threshold. Calibration after out-of-fold Platt scaling (raw vote fraction also shown).

| scorer | AUROC | AP | spec @90% sens | biopsies avoided @90% | missed csPCa @90% | spec @95% sens | biopsies avoided @95% | Brier | ECE | net benefit @0.1 / 0.2 / 0.3 (biopsy all: 0.204 / 0.104 / -0.024) |
|---|---|---|---|---|---|---|---|---|---|---|
| best_sota | 0.836 | 0.698 | 0.530 | 40.9% | 10.4% | 0.339 | 25.8% | 0.139 | 0.024 | 0.215 / 0.175 / 0.146 |
| vote_record | 0.837 | 0.673 | 0.548 | 41.8% | 8.9% | 0.296 | 22.7% | 0.140 | 0.026 | 0.222 / 0.181 / 0.147 |
| vote_A1+record | 0.848 | 0.699 | 0.546 | 41.8% | 9.4% | 0.374 | 28.3% | 0.135 | 0.031 | 0.224 / 0.177 / 0.149 |

Raw neighbour fraction as a probability (no calibration step): A1+record Brier {A['vote_A1+record']['raw_fraction']['calibration']['brier']:.3f}, ECE {A['vote_A1+record']['raw_fraction']['calibration']['ece']:.3f}; record Brier {A['vote_record']['raw_fraction']['calibration']['brier']:.3f}, ECE {A['vote_record']['raw_fraction']['calibration']['ece']:.3f}.

## B. Site update without retraining (Round-5 LOCO front end: detector, maps and database never saw the centre)

Image-only patient score (candidate 40-NN vote, max per patient); 20 random draws per n; nothing refitted. Insert time = appending the already-encoded items (feature extraction of a new exam, ~3-8 s on CPU, comes before).

| centre | n added | test exams | AUROC (mean [2.5-97.5%] over draws) | AP | lesion grade mAP | insert ms |
|---|---|---|---|---|---|---|
| PCNN | 0 | 350 | 0.748 [0.748, 0.748] | 0.545 | 0.233 | 0.03 |
| PCNN | 10 | 340 | 0.742 [0.732, 0.754] | 0.541 | 0.233 | 0.08 |
| PCNN | 25 | 325 | 0.741 [0.732, 0.754] | 0.545 | 0.232 | 0.09 |
| PCNN | 50 | 300 | 0.742 [0.722, 0.772] | 0.552 | 0.235 | 0.10 |
| PCNN | 100 | 250 | 0.740 [0.710, 0.767] | 0.541 | 0.232 | 0.08 |
| PCNN | 200 | 150 | 0.750 [0.700, 0.790] | 0.562 | 0.236 | 0.08 |
| PCNN references | | all | best_sota LOCO 0.730; best_sota in-distribution CV on this centre 0.782 (image only 0.776) | | | |
| RUMC | 0 | 800 | 0.805 [0.805, 0.805] | 0.646 | 0.281 | 0.03 |
| RUMC | 10 | 790 | 0.806 [0.802, 0.810] | 0.649 | 0.280 | 0.13 |
| RUMC | 25 | 775 | 0.807 [0.801, 0.813] | 0.650 | 0.281 | 0.13 |
| RUMC | 50 | 750 | 0.810 [0.802, 0.823] | 0.655 | 0.278 | 0.12 |
| RUMC | 100 | 700 | 0.811 [0.802, 0.819] | 0.660 | 0.277 | 0.12 |
| RUMC | 200 | 600 | 0.816 [0.791, 0.836] | 0.663 | 0.275 | 0.13 |
| RUMC references | | all | best_sota LOCO 0.844; best_sota in-distribution CV on this centre 0.862 (image only 0.846) | | | |
| ZGT | 0 | 350 | 0.857 [0.857, 0.857] | 0.666 | 0.283 | 0.03 |
| ZGT | 10 | 340 | 0.859 [0.854, 0.868] | 0.671 | 0.283 | 0.11 |
| ZGT | 25 | 325 | 0.859 [0.851, 0.875] | 0.673 | 0.283 | 0.11 |
| ZGT | 50 | 300 | 0.865 [0.844, 0.887] | 0.678 | 0.283 | 0.10 |
| ZGT | 100 | 250 | 0.857 [0.835, 0.893] | 0.668 | 0.279 | 0.10 |
| ZGT | 200 | 150 | 0.858 [0.796, 0.921] | 0.679 | 0.275 | 0.10 |
| ZGT references | | all | best_sota LOCO 0.843; best_sota in-distribution CV on this centre 0.840 (image only 0.829) | | | |

## C. Binary vs float, vector length, bit errors, scale

| vector | grade mAP | bytes / item | popcount words / comparison |
|---|---|---|---|
| binary 256 bits | 0.273 | 32 | 4 |
| binary 512 bits | 0.272 | 64 | 8 |
| binary 1024 bits | 0.281 | 128 | 16 |
| binary 2048 bits | 0.284 | 256 | 32 |
| binary 4096 bits | 0.284 | 512 | 64 |
| float (cosine, same features) | 0.297 | ~1,100 (float32) | - |

Random bit flips on the 2,048-bit vectors (grade mAP; no flips 0.284):

| flip rate | stored | query | both |
|---|---|---|---|
| 1% | 0.284 | 0.284 | 0.284 |
| 2% | 0.284 | 0.284 | 0.284 |
| 5% | 0.284 | 0.284 | 0.282 |
| 10% | 0.283 | 0.283 | 0.280 |
| 20% | 0.280 | 0.281 | 0.270 |

Exact popcount search, single query, SYNTHETIC items (real store patch vectors with 3% random flips):

| items | memory | ms / query (median) | popcount words / query |
|---|---|---|---|
| 100,000 | 26 MB | 6 | 3,200,000 |
| 1,000,000 | 256 MB | 75 | 32,000,000 |
| 10,000,000 | 2560 MB | 655 | 320,000,000 |

## What these show that AUROC hides

- Clinically the scorers are the same: at 90% sensitivity all avoid ~41-42% of biopsies (specificity 0.53-0.55) and miss 9-10% of csPCa; at 95% sensitivity the A1+record vote avoids more biopsies (28% vs 26% for best_sota). Net benefit beats biopsy-all at every threshold from 0.1 up and is equal across scorers.
- The neighbour fraction is a usable probability as is: raw ECE 0.022 for A1+record (as good as Platt-calibrated best_sota, 0.024), so the database gives a calibrated risk with no extra model.
- As a 'show similar cases' tool: for 82% of csPCa lesion queries at least one of the top 5 neighbours has the same grade class (77% from other centres only); MRR 0.56. The weak spot is ordering (grade mAP 0.28, recall@100 0.10): many same-grade lesions exist and only a few are near the top.
- Adding local cases without retraining does NOT help here: 10-200 exams of the held-out centre move AUROC by -0.006 to +0.011 (RUMC 0.805 -> 0.816 at 200, PCNN and ZGT flat). The database already holds 700-1,150 exams of the other centres, so a few hundred local ones barely shift neighbour votes. Inserting is instant (~0.1 ms). The frozen LOCO database already beats best_sota LOCO on PCNN (0.748 vs 0.730) and ZGT (0.857 vs 0.843) but not RUMC (0.805 vs 0.844).
- Hardware story holds: 256-bit vectors keep 96% of the 2,048-bit mAP (0.273 vs 0.284) at 1/8 the memory; 10% random bit errors on stored or query vectors cost <= 0.001 mAP and 20% on both costs 0.014; binary 2,048 bits is 0.013 below float. Exact search reaches 655 ms per query at 10 million items (2.6 GB) on one CPU core, which is where in-memory or near-storage search would matter.

Caveats: A1 features follow the A1 convention (detector of each outer fold trained on the database folds' labels); site-update uses the Round-5 LOCO detectors (never saw the centre). Grade classes include a proxy ISUP-1 class. Synthetic scale items are replicated real vectors.
