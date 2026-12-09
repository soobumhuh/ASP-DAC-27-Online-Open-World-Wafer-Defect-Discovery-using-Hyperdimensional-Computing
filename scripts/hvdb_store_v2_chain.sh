#!/bin/bash
# Store v2 (front end = 1,000-epoch focal+CE detector, Dataset505 fold 0) next to v1. CPU only. v1 store files and the
# sohuh_hvdb_v1_* Qdrant collections are not touched (v2 uses /data/hvdb/store/v2_feat, /data/hvdb/store/v2,
# sohuh_hvdb_v2_*). Resumable: feature shards resume, build refuses to overwrite an existing store.
set -u
cd /data/hvdb/repo_met
PY=/data/sota/envs/nnunet/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=""
L=/data/hvdb/logs
log() { echo "$(date -u +%FT%TZ) $*"; }
log "v2 front-end features (picai 8 shards, p158, liss)"
for s in 0 1 2 3 4 5 6 7; do
  $PY scripts/hvdb_store_features.py --front-end v2 --source picai --shard $s --nshard 8 > $L/store2_feat_picai_$s.log 2>&1 &
done
$PY scripts/hvdb_store_features.py --front-end v2 --source p158 > $L/store2_feat_p158.log 2>&1 &
$PY scripts/hvdb_store_features.py --front-end v2 --source liss > $L/store2_feat_liss.log 2>&1 &
wait
export PYTHONPATH=/data/hvdb/pylib
log "build v2"
[ -f /data/hvdb/store/v2/manifest.json ] || { $PY scripts/hvdb_store_build.py build --store /data/hvdb/store/v2 --feat-dir /data/hvdb/store/v2_feat > $L/store2_build.log 2>&1 || { log "build failed"; exit 1; }
  for src in p158 liss; do
    $PY scripts/hvdb_store_build.py ingest --store /data/hvdb/store/v2 --source $src --feat-dir /data/hvdb/store/v2_feat >> $L/store2_build.log 2>&1 || { log "ingest $src failed"; exit 1; }
  done; }
log "bench + Qdrant mirror (sohuh_hvdb_v2_*)"
$PY scripts/hvdb_store_bench.py --store /data/hvdb/store/v2 --prefix sohuh_hvdb_v2_ > $L/store2_bench.log 2>&1 || { log "bench failed"; exit 1; }
mkdir -p results/hvdb/v2
cp /data/hvdb/store/v2/bench.json results/hvdb/v2/store_v2_bench.json
cp /data/hvdb/store/v2/manifest.json results/hvdb/v2/store_v2_manifest.json
log "store v2 chain done"
