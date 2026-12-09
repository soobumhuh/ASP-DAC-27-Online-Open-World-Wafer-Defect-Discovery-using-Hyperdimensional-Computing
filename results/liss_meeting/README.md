# Liss meeting material (2026-12-09)

Generated on the server from the de-identified UCSD copy (`/data/liss_deid`) and the de-identified label extract;
CPU only. **The figures and tables stay on the server** (`/data/liss_work/repo/results/liss_meeting/`): they are
images and biopsy labels of UCSD research patients and this repository is public, so only the scripts are committed.

| output (server only) | script |
|---|---|
| `exam_<code>.png`, `exam_figures.csv`: T2W / ADC / RSIrs (meanFwdRev) / best_sota lesion map on T2W, one axial slice through the top candidate | `scripts/liss_meeting_figs.py --exams <codes>` |
| `similar_cases_<code>.png/.csv`: a UCSD query region and its 5 nearest regions in hypervector store v1, UCSD items excluded | `scripts/liss_meeting_simcase.py --query liss:liss_<n>:r<i>` |
| `missing_grade_groups.md/.csv`: export exams without a usable Grade Group (not in sheet / in sheet without GG / no research date) | `scripts/liss_meeting_missing_gg.py` |

Lesion maps are rebuilt from the candidates saved by the round-2 frozen run (`/data/liss_work/r2/eval_meanfr/cases.pkl`),
painted exactly as `apply_final.native_case` does; RSIrs is resampled from its own LPH frame with `external_liss.to_sitk`.
