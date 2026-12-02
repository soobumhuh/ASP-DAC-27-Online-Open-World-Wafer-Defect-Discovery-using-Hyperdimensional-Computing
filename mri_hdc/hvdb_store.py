"""Persistent hypervector database (store v1): frozen encoders, file-backed tables, exact popcount search, Qdrant mirror.

Layout of a store directory
  manifest.json            store / encoder / front-end versions, D, tables and their blocks, item counts
  encoders.pkl             FrozenEncoders (fitted once; never refitted when items are added)
  <table>/bits_<block>.npy packed bits (n, D / 8) uint8 per block, <table>/has_<block>.npy (n,) bool
  <table>/meta.pkl         payload columns {name: (n,) array}; 'id' unique; 'alive' tombstones for deletes
Tables and blocks
  regions   content (front-end features of the region), record (best_sota detector-output record)
  patches   content (fixed 12 x 12 px grid cells of the crop, every kept slice, gland fraction >= 0.5)
  patients  img (content of the exam's top-1 candidate, gland if none), img_record, gland, clin, omics, path and
            'patient' = majority bundle of the present slots, each bound (XOR) to its role HV (IMG / GLAND / CLIN /
            OMICS / PATH); omics and path are empty until such data exist
Search: Hamming distance summed over the query's blocks (an item missing a block gets D / 2 for it, the expected
distance of an unrelated vector); payload filters: {col: value | [values] | ('!=', v) | ('range', lo, hi)}.
Labels (grade, csPCa, lesion fraction) live in the payload only, never in a vector.
"""
from __future__ import annotations

import json
import os
import pickle
import time

import numpy as np

from . import hvdb as H
from . import patient as PT
from . import rescorer as RS
from .memory import bundle

STORE_VERSION = "hvdb-store-v1"
TABLE_BLOCKS = {"regions": ["content", "record"], "patches": ["content"],
                "patients": ["img", "img_record", "gland", "clin", "omics", "path", "patient"]}
ROLES = ["IMG", "GLAND", "CLIN", "OMICS", "PATH"]


class FrozenEncoders:
    """Every encoder of the store, fitted once on reference data (PI-CAI) and then frozen."""

    def __init__(self, D: int = 2048, seed: int = 2026):
        self.D, self.version = D, f"enc-v1-D{D}-s{seed}"
        self.content = H.ContentEncoder(256, D, seed=seed)
        rng = np.random.default_rng(seed + 1)
        self.roles = {r: rng.integers(0, 2, D, dtype=np.uint8) for r in ROLES}
        self.tie = rng.integers(0, 2, D, dtype=np.uint8)

    def fit(self, content_ref: np.ndarray, record_ref: list, fields: list, clin_rows: dict, clin_cases: list,
            clin_fields: list):
        self.content.fit(np.asarray(content_ref, np.float32))
        self.fields = fields
        self.record = H.record_encoder(self.D, fields, record_ref)
        old = PT.D
        PT.D = self.D
        try:
            self.clin = PT.ClinicalRecords(clin_rows, {}, clin_cases, seed=0, fields=clin_fields)
        finally:
            PT.D = old
        self.clin_fields = clin_fields
        return self

    def enc_content(self, X):
        return self.content.encode(np.asarray(X, np.float32))

    def enc_record(self, feats: list):
        return H.encode_record(self.record, feats)

    def enc_clin(self, values: list):
        """values: [{psad, psa, prostate_volume, patient_age} (str or float or None)]."""
        old = PT.D
        PT.D = self.D
        try:
            rows = {i: {k: ("" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)) for k, v in r.items()}
                    for i, r in enumerate(values)}
            self.clin.rows = rows
            return self.clin.hv(list(range(len(values))))
        finally:
            PT.D = old

    def patient(self, slots: dict) -> np.ndarray:
        """slots: {role: (D,) bits or None} -> bundled patient HV over the present slots."""
        parts = [v[None] ^ self.roles[r] for r, v in slots.items() if v is not None]
        return bundle(parts, self.tie)[0] if len(parts) > 1 else parts[0][0]


class Table:
    def __init__(self, path, blocks, D):
        self.path, self.blocks, self.D, self.W = path, blocks, D, D // 8
        os.makedirs(path, exist_ok=True)
        mp = os.path.join(path, "meta.pkl")
        if os.path.exists(mp):
            self.meta = pickle.load(open(mp, "rb"))
            self.bits = {b: np.load(os.path.join(path, f"bits_{b}.npy")) for b in blocks}
            self.has = {b: np.load(os.path.join(path, f"has_{b}.npy")) for b in blocks}
        else:
            self.meta = {"id": np.array([], dtype=object), "alive": np.array([], bool)}
            self.bits = {b: np.zeros((0, self.W), np.uint8) for b in blocks}
            self.has = {b: np.zeros(0, bool) for b in blocks}
        self._index = None

    def __len__(self):
        return int(self.meta["alive"].sum())

    def save(self):
        for b in self.blocks:
            np.save(os.path.join(self.path, f"bits_{b}.npy"), self.bits[b])
            np.save(os.path.join(self.path, f"has_{b}.npy"), self.has[b])
        pickle.dump(self.meta, open(os.path.join(self.path, "meta.pkl.tmp"), "wb"), protocol=4)
        os.replace(os.path.join(self.path, "meta.pkl.tmp"), os.path.join(self.path, "meta.pkl"))

    def add(self, ids, blocks: dict, payload: dict):
        """blocks: {block: (n, D) {0,1} bits or None}; payload: {column: list of n values}."""
        n = len(ids)
        known = set(self.meta["id"].tolist())
        assert not (set(ids) & known), "duplicate ids"
        for b in self.blocks:
            v = blocks.get(b)
            packed = np.packbits(np.asarray(v, np.uint8), axis=1) if v is not None else np.zeros((n, self.W), np.uint8)
            self.bits[b] = np.concatenate([self.bits[b], packed])
            self.has[b] = np.concatenate([self.has[b], np.full(n, v is not None)])
        old = len(self.meta["id"])
        cols = set(self.meta) | set(payload) | {"id", "alive"}
        new = {}
        for c in cols:
            prev = self.meta.get(c, np.full(old, None, dtype=object))
            add = np.array(ids, dtype=object) if c == "id" else np.ones(n, bool) if c == "alive" else \
                np.array(payload.get(c, [None] * n), dtype=object)
            new[c] = np.concatenate([np.asarray(prev, dtype=object) if c != "alive" else prev, add]) if c != "alive" \
                else np.concatenate([prev, add])
        self.meta = new
        self._index = None

    def delete(self, ids):
        m = np.isin(self.meta["id"], list(ids))
        self.meta["alive"][m] = False
        return int(m.sum())

    def update(self, id_, **payload):
        i = np.where(self.meta["id"] == id_)[0]
        assert len(i) == 1, id_
        for k, v in payload.items():
            if k not in self.meta:
                self.meta[k] = np.full(len(self.meta["id"]), None, dtype=object)
            self.meta[k][i[0]] = v

    def row(self, i):
        return {k: v[i] for k, v in self.meta.items()}

    def mask(self, flt: dict | None):
        m = self.meta["alive"].copy()
        for col, cond in (flt or {}).items():
            v = self.meta[col]
            if isinstance(cond, tuple) and cond[0] == "!=":
                m &= v != cond[1]
            elif isinstance(cond, tuple) and cond[0] == "range":
                vv = np.array([x if x is not None else np.nan for x in v], float)
                m &= (vv >= cond[1]) & (vv <= cond[2])
            elif isinstance(cond, (list, set)):
                m &= np.isin(v, list(cond))
            else:
                m &= v == cond
        return m

    def search(self, query: dict, k: int = 10, flt: dict = None, weights: dict = None):
        """query: {block: (D/8,) packed or (D,) bits}. Returns [(row, distance)] of the k nearest live items."""
        m = self.mask(flt)
        idx = np.where(m)[0]
        if len(idx) == 0:
            return []
        dist = np.zeros(len(idx))
        for b, q in query.items():
            q = np.asarray(q, np.uint8)
            q = np.packbits(q) if q.shape[-1] == self.D else q
            Xb = self.bits[b][idx]
            d = np.bitwise_count(np.ascontiguousarray(Xb).view(np.uint64) ^ np.ascontiguousarray(q).view(np.uint64)).sum(1)
            d = np.where(self.has[b][idx], d, self.D / 2)
            dist += (weights or {}).get(b, 1.0) * d
        o = np.argsort(dist, kind="stable")[:k]
        return [(int(idx[j]), float(dist[j])) for j in o]


class HVStore:
    def __init__(self, root: str):
        self.root = root
        mf = os.path.join(root, "manifest.json")
        self.manifest = json.load(open(mf)) if os.path.exists(mf) else None
        self.enc = pickle.load(open(os.path.join(root, "encoders.pkl"), "rb")) if self.manifest else None
        D = self.manifest["D"] if self.manifest else None
        self.tables = {t: Table(os.path.join(root, t), b, D) for t, b in TABLE_BLOCKS.items()} if self.manifest else {}

    @classmethod
    def create(cls, root, enc: FrozenEncoders, front_end: dict):
        os.makedirs(root, exist_ok=True)
        pickle.dump(enc, open(os.path.join(root, "encoders.pkl"), "wb"))
        json.dump({"store": STORE_VERSION, "encoders": enc.version, "front_end": front_end, "D": enc.D,
                   "tables": TABLE_BLOCKS, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                  open(os.path.join(root, "manifest.json"), "w"), indent=1)
        return cls(root)

    def save(self):
        for t in self.tables.values():
            t.save()
        self.manifest["counts"] = {n: len(t) for n, t in self.tables.items()}
        self.manifest["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        json.dump(self.manifest, open(os.path.join(self.root, "manifest.json"), "w"), indent=1)

    def query_by_id(self, table, id_, k=10, blocks=None, flt=None, exclude_same=None):
        t = self.tables[table]
        i = np.where(t.meta["id"] == id_)[0][0]
        q = {b: t.bits[b][i] for b in (blocks or t.blocks) if t.has[b][i]}
        flt = dict(flt or {})
        if exclude_same:
            flt[exclude_same] = ("!=", t.meta[exclude_same][i])
        return [(t.row(j), d) for j, d in t.search(q, k + 1, flt) if j != i][:k]

    # ------------------------------------------------------------------ Qdrant mirror
    def to_qdrant(self, client, prefix="sohuh_hvdb_v1_", tables=("regions", "patients", "patches"), batch=256,
                  index_fields=("zone", "centre", "source", "kind", "patient", "exam")):
        from qdrant_client import models as qm
        out = {}
        for tn in tables:
            t = self.tables[tn]
            name = prefix + tn
            if client.collection_exists(name):
                client.delete_collection(name)
            client.create_collection(name, vectors_config={b: qm.VectorParams(size=t.D, distance=qm.Distance.DOT,
                                                                              datatype=qm.Datatype.FLOAT16, on_disk=True)
                                                           for b in t.blocks},
                                     quantization_config=qm.BinaryQuantization(binary=qm.BinaryQuantizationConfig(always_ram=True)),
                                     optimizers_config=qm.OptimizersConfigDiff(indexing_threshold=20000))
            for f in index_fields:
                if f in t.meta:
                    sch = qm.PayloadSchemaType.INTEGER if f in ("zone", "patient") else qm.PayloadSchemaType.KEYWORD
                    client.create_payload_index(name, f, field_schema=sch)
            t0 = time.time()
            alive = np.where(t.meta["alive"])[0]
            for s in range(0, len(alive), batch):
                pts = []
                for i in alive[s:s + batch]:
                    vec = {b: (np.unpackbits(t.bits[b][i]).astype(np.float32) * 2 - 1).astype(np.float16).tolist()
                           for b in t.blocks if t.has[b][i]}
                    pl = {k: (v[i].item() if hasattr(v[i], "item") else v[i]) for k, v in t.meta.items()
                          if k != "alive" and v[i] is not None and not (isinstance(v[i], float) and np.isnan(v[i]))}
                    pts.append(qm.PointStruct(id=int(i), vector=vec, payload=pl))
                client.upsert(name, points=pts, wait=False)
            while client.get_collection(name).status != qm.CollectionStatus.GREEN:
                time.sleep(2)
            out[tn] = {"points": client.get_collection(name).points_count, "upload_s": time.time() - t0}
        return out
