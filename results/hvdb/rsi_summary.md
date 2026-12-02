# RSIrs as a 4th content channel in the hypervector database (UCSD Liss, de-identified)

Data: de-identified copy of the UCSD RSI export (/data/liss_deid), Liss round-2 inputs (fwd+rev-mean DWI / ADC, own segmenter, empty-candidate fallback). Labelled exams: 28 (csPCa = GG >= 2: 17). Labels are used only for scoring; study codes only, no identifiers. CPU only, no GPU.

Region = best_sota's top-1 candidate per exam (reproduces the round-2 candidates exactly: 106 candidates / 44 exams). Record HV = best_sota's encoder (level edges from the PI-CAI database). Content = frozen ResNet-18 layer 2 per channel (T2W, ADC, HBV), region mean + core max, SimHash D = 2,048. RSIrs channel = the same ResNet pooling of the gland-z-scored RSIrs map (meanFwdRev_RSIrs on the T2W crop grid) SimHashed, concatenated with a bundled level-coded HV of region and gland RSIrs max / 90th percentile / mean. Every statistic-based encoder is refitted leave-one-out on the other 27 exams.

## 1. Within Liss: leave-one-out kNN vote (k = 5), patient AUROC for csPCa

| variant | AUROC [95% CI] | Δ vs record [95% CI] | same-batch share of top-5 (base 0.51) |
|---|---|---|---|
| record | 0.588 [0.374, 0.800] | +0.000 [+0.000, +0.000] | 0.56 |
| record+content | 0.615 [0.386, 0.831] | +0.027 [-0.097, +0.156] | 0.54 |
| record+RSIrs | 0.433 [0.214, 0.687] | -0.155 [-0.429, +0.148] | 0.55 |
| record+content+RSIrs | 0.642 [0.401, 0.870] | +0.053 [-0.246, +0.356] | 0.58 |
| RSIrs only | 0.310 [0.106, 0.561] | -0.278 [-0.578, +0.063] | 0.52 |
| content only | 0.353 [0.146, 0.574] | -0.235 [-0.469, +0.000] | 0.49 |
| max RSIrs (scalar) | 0.749 [0.525, 0.928] | +0.160 [-0.112, +0.437] | - |

Batch = the PDS68xx cohort (2023-24, b 0/600/1200/1800 protocol), which holds 10 of the 11 GG0 exams; a share near the base rate means neighbours are not chosen by batch.

## 2. Cross-dataset: Liss candidates queried against the PI-CAI database (all 1,500 exams, no RSIrs)

Zone-filtered 40-NN TP vote with prior (the CV T7 setting), content standardised with PI-CAI statistics, patient score = max candidate score; paired bootstrap vs best_sota's own round-2 Liss score.

| scorer | AUROC [95% CI] | Δ vs best_sota [95% CI] |
|---|---|---|
| best_sota (round 2) | 0.786 [0.589, 0.950] | - |
| PI-CAI HVDB, record | 0.797 [0.614, 0.956] | +0.011 [-0.119, +0.151] |
| PI-CAI HVDB, record+content | 0.746 [0.544, 0.922] | -0.040 [-0.187, +0.119] |

## Reading

- RSIrs as a hypervector channel does not help: record + RSIrs and RSIrs-only neighbour votes are below record only (and RSIrs-only is below chance), while the plain max-RSIrs scalar remains the strongest single Liss score (0.749). Neighbour votes over 27 exams are too few for an RSIrs similarity space to carry the label; a scalar threshold uses the RSIrs signal directly.
- Searching the PI-CAI database from Liss candidates (record only) gives 0.797, the same as best_sota's 0.786: the retrieval scorer transfers to the UCSD data as well as the prototype re-scorer, but no better.
- Caveats: n = 28 (17 csPCa), CIs span ~0.4; GG0 almost all in one acquisition batch (larger glands, older protocol), so any score correlated with batch looks good; no PSA; one GG4 exam relies on the fallback candidate. Nothing here was tuned on labels (k = 5 and k = 40 fixed in advance).

Correction (2026-12-02): the first version compared Liss and PI-CAI content vectors with different channel orderings; fixed (to_picai), record+content cross-dataset AUROC 0.778 -> 0.746. Record-only and within-Liss numbers unchanged.
