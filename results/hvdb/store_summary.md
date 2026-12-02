# Persistent hypervector database: store v1

Store `hvdb-store-v1` at /data/hvdb/store/v1 (server only), encoders `enc-v1-D2048-s2026`, front end `nnunet503_fold0_dec3` (nnU-Net csPCa detector Dataset503 split fold0, decoder stage 3, region mean + core max, CPU inference), D = 2048 bits. Built with CPU only.

## What is in it

| table | items | vectors (blocks) | bytes / item on disk |
|---|---|---|---|
| regions (best_sota out-of-fold candidates + GT lesions; external candidates) | 4,165 | content, record | 617 |
| patches (12 x 12 px grid, every kept slice, gland >= 50%; no detection) | 376,075 | content | 360 |
| patients (slots IMG, GLAND, CLIN, OMICS, PATH + bundled patient HV) | 1,702 | img, img_record, gland, clin, omics, path, patient | 1938 |

Total on disk 144 MB; each vector block is 256 B (packed bits). Sources: PI-CAI 1,500 exams (build), Prostate158 158 exams and Liss (de-identified, study codes only) 44 exams added by ingest with the frozen encoders (no refitting). OMICS and PATH slots are empty (no such data yet).

Item schema: id (`source:exam:r<i>` / `p<slice>_<row>_<col>` / `source:exam`), exam, study, patient, source, kind, zone, size, detector score, slice / slice_z / row / col (patches), gland / PZ / TZ fractions, centre, scanner, provenance (detector maps, front-end and encoder version); labels (region ISUP / csPCa, case csPCa / grade, lesion fraction of a patch) are payload only, never in a vector.

## Speed

| search | items | median ms | p95 ms | recall@10 vs exact |
|---|---|---|---|---|
| numpy exact popcount, regions/no_filter | 4,165 | 0.58 | 0.60 | 1 |
| numpy exact popcount, regions/filter | 4,165 | 0.53 | 0.54 | 1 |
| numpy exact popcount, patches/no_filter | 376,075 | 55.85 | 58.04 | 1 |
| numpy exact popcount, patches/filter | 376,075 | 52.02 | 53.33 | 1 |
| numpy exact popcount, patients/no_filter | 1,702 | 0.31 | 0.32 | 1 |
| numpy exact popcount, patients/filter | 1,702 | 0.29 | 0.29 | 1 |
| Qdrant 1.18 (gRPC, binary quantization), regions/hnsw_bq | 4,165 | 0.88 | 1.00 | 1.000 |
| Qdrant 1.18 (gRPC, binary quantization), regions/hnsw_bq_rescore | 4,165 | 0.91 | 1.04 | 1.000 |
| Qdrant 1.18 (gRPC, binary quantization), regions/exact | 4,165 | 0.99 | 1.08 | 1.000 |
| Qdrant 1.18 (gRPC, binary quantization), patches/hnsw_bq | 376,075 | 2.27 | 2.64 | 1.000 |
| Qdrant 1.18 (gRPC, binary quantization), patches/hnsw_bq_rescore | 376,075 | 2.32 | 2.72 | 1.000 |
| Qdrant 1.18 (gRPC, binary quantization), patches/exact | 376,075 | 28.56 | 31.96 | 1.000 |
| Qdrant 1.18 (gRPC, binary quantization), patients/hnsw_bq | 1,702 | 0.88 | 1.06 | 1.000 |
| Qdrant 1.18 (gRPC, binary quantization), patients/hnsw_bq_rescore | 1,702 | 0.86 | 1.05 | 1.000 |
| Qdrant 1.18 (gRPC, binary quantization), patients/exact | 1,702 | 0.85 | 0.95 | 1.000 |
| numpy exact, synthetic 100,000 items (26 MB) | 100,000 | 4.4 | 4.7 | 1 |
| numpy exact, synthetic 1,000,000 items (256 MB) | 1,000,000 | 62.4 | 63.7 | 1 |
| Qdrant HNSW + BQ rescore, synthetic 100,000 items (upload 18 s) | 100,000 | 1.62 | 2.14 | 1.000 |

Qdrant upload (permanent collections sohuh_hvdb_v1_regions / _patients / _patches, payload indexes on zone, centre, source, kind, patient, exam): regions 4,165 points in 5 s, patients 1,702 points in 5 s, patches 376,075 points in 225 s. Synthetic items = real patch vectors replicated with 3% random bit flips. Queries are stored items (their own exact match counts).

## Retrieval sanity (inside the store)

Encoders were fitted once on all PI-CAI data (label-free), so PI-CAI rows are in-sample; out-of-fold numbers remain the accuracy reference.

| check | store v1 | reference |
|---|---|---|
| GT-lesion query, csPCa among 10 nearest regions of other patients | 0.690 (base rate 0.217) | out-of-fold A1+record 0.664 |
| lesion patch (>= 50% lesion) query, lesion patches among 10 nearest of other patients | 0.735 (base rate 0.035) | - |
| same-centre share of those patch neighbours | 0.48 | centre share of the store |
| PI-CAI patient csPCa, 20-NN vote AUROC, img + record + clinical | 0.853 | out-of-fold A1+record 0.848, best_sota 0.836 |
| same, img + record | 0.846 | |
| same, bundled patient HV (IMG + GLAND + CLIN slots) | 0.839 | |
| same, clinical slot only | 0.723 | PSAD alone 0.722 |
| ingested Prostate158 patients vs PI-CAI patients, img + record vote AUROC (n 158) | 0.782 | best_sota 0.832 |
| ingested Liss patients vs PI-CAI patients, img + record vote AUROC (n 28) | 0.639 | best_sota 0.786 |

## API (mri_hdc/hvdb_store.py)

`HVStore(root)` / `HVStore.create(root, FrozenEncoders, front_end)`; per table: `add(ids, blocks, payload)`, `delete(ids)` (tombstone), `update(id, **payload)`, `search({block: bits}, k, filter, weights)` with filters `{col: value | [values] | ('!=', v) | ('range', lo, hi)}` (partial queries: give only the blocks you have; an item missing a block counts D/2 for it), `HVStore.query_by_id(table, id, k, exclude_same='patient')`, `HVStore.to_qdrant(client)`. Ingest chain for a new exam: segmenter + slices (external_*.py build) -> best_sota candidates -> hvdb_store_plan.py -> hvdb_store_features.py (frozen front end) -> hvdb_store_build.py ingest.

## Caveats

- Front end = the fold-0 detector (trained on PI-CAI folds 1-4): PI-CAI folds 1-4 items are in-sample for the front end, fold 0 and external sets are not. An all-data detector would need GPU training.
- Ingest reuses already computed segmenter / best_sota candidate outputs for Prostate158 and Liss; the front end runs at about 3 s per exam (CPU) and encoding + insert takes 1-2 s per source.
- External patient retrieval (Prostate158 0.78, Liss 0.64) is below best_sota on those sets: the store is a search layer, not yet a better classifier.
- Qdrant recall is 1.000 in every mode at these sizes; with HNSW this may drop at larger scales or other ef settings.
- OMICS / PATH slots are wired but empty.
