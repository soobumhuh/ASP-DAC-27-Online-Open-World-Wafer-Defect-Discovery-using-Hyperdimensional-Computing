#!/bin/bash
# Store v2 candidate chain (CPU only): wait for the nn505 outer-fold content features (extraction already running),
# re-run v1-baseline metrics A with per-query output, retrieval benchmark + metrics A/C on nn505 content,
# paired comparison vs v1. Each stage skips when its output exists, so the chain can be re-launched.
set -u
cd /data/hvdb/repo_met
PY=/data/sota/envs/nnunet/bin/python
export PYTHONPATH=scripts OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=""
L=/data/hvdb/logs
I=/data/hvdb/items
log() { echo "$(date -u +%FT%TZ) $*"; }

log "v1 baseline metrics A (per-query)"
[ -f /data/hvdb/metrics_v1b/A_retrieval_perquery.pkl ] || \
  HVDB_METRICS_OUT=/data/hvdb/metrics_v1b $PY scripts/hvdb_metrics.py A > $L/metrics_v1b_A2.log 2>&1

log "waiting for nn505 features"
while [ ! -f $I/nnunet505_fold4.npy ] || [ ! -f $I/nnunet505_gland.pkl ]; do
  if ! pgrep -f "hvdb_nnunet_features.py.*nnunet505" > /dev/null; then
    sleep 30
    if [ ! -f $I/nnunet505_fold4.npy ] || [ ! -f $I/nnunet505_gland.pkl ]; then
      log "extraction processes gone but outputs missing: $(ls $I/nnunet505_tmp)"; exit 1
    fi
  fi
  sleep 60
done
sleep 20  # let the assembling process finish writing
log "features ready: $(ls $I | grep nnunet505)"

for f in 0 1 2 3 4; do ln -sf /data/hvdb/retr_v1b/cells_f$f.pkl /data/hvdb/retr_v2/cells_f$f.pkl; done  # ResNet cells, label-free, detector-independent
export HVDB_RETR_OUT=/data/hvdb/retr_v2 HVDB_GLAND=$I/nnunet505_gland.pkl
log "retrieval benchmark v2 (5 folds in parallel)"
for f in 0 1 2 3 4; do
  [ -f /data/hvdb/retr_v2/res_f$f.pkl ] || \
    $PY scripts/hvdb_retr.py run --fold $f --feat "$I/nnunet505_fold{f}.npy" > $L/retr_v2_f$f.log 2>&1 &
done
wait
$PY scripts/hvdb_retr.py agg > $L/retr_v2_agg.log 2>&1 || { log "retr agg failed"; exit 1; }

export HVDB_FEAT="$I/nnunet505_fold{f}.npy" HVDB_METRICS_OUT=/data/hvdb/metrics_v2
log "metrics A + C v2"
[ -f /data/hvdb/metrics_v2/A_retrieval_perquery.pkl ] || $PY scripts/hvdb_metrics.py A > $L/metrics_v2_A.log 2>&1 &
[ -f /data/hvdb/metrics_v2/C_hardware.json ] || $PY scripts/hvdb_metrics.py C > $L/metrics_v2_C.log 2>&1 &
wait

log "paired comparison"
mkdir -p results/hvdb/v2
$PY scripts/hvdb_v2_compare.py --v1 /data/hvdb/retr_v1b --v2 /data/hvdb/retr_v2 --m1 /data/hvdb/metrics_v1b \
  --m2 /data/hvdb/metrics_v2 --out results/hvdb/v2/compare.json > $L/v2_compare.log 2>&1 || { log "compare failed"; exit 1; }
cp /data/hvdb/retr_v2/benchmark.json results/hvdb/v2/retrieval_benchmark_v2.json
cp /data/hvdb/retr_v1b/benchmark.json results/hvdb/v2/retrieval_benchmark_v1b.json
cp /data/hvdb/metrics_v2/A_retrieval.json results/hvdb/v2/metrics_A_v2.json
cp /data/hvdb/metrics_v1b/A_retrieval.json results/hvdb/v2/metrics_A_v1b.json
cp /data/hvdb/metrics_v2/C_hardware.json results/hvdb/v2/metrics_C_v2.json 2>/dev/null
cat $L/v2_compare.log
log "chain done"
