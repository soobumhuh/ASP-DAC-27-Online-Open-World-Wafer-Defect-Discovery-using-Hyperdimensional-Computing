#!/usr/bin/env python3
"""Hypervector database on the UCSD Liss RSI export (de-identified copy): does an RSIrs content channel make items more
meaningful? CPU only. Labels (de-identified GG per study code) are used only for scoring, never inside a hypervector.

Stages
  items   best_sota's frozen final model on the Liss round-2 slices (meanFwdRev DWI / ADC, own segmenter, empty-candidate
          fallback; exactly the run that gave patient AUROC 0.786): candidates with their record fields; the top-1
          candidate (highest confidence) is the exam's region (the best patient setting in the PI-CAI HVDB), the
          gland when an exam has no candidate. Must reproduce the saved round-2 candidates.
  rsi     RSIrs (meanFwdRev_RSIrs, the RSI pipeline's fwd+rev mean, same distortion state as the DWI used) resampled to
          the T2W grid and cut to the same 96 x 96 crop / kept slices as the image channels; raw values kept for
          statistics, gland-z-scored copy for the CNN
  feats   frozen ResNet-18 layer-2 maps per channel (T2W, ADC, HBV, RSIrs each fed alone, as the PI-CAI per-channel
          content), pooled in the region (mean + core max) and in the gland; RSIrs stats in the region and gland
          (max, 90th percentile, mean)
  eval    within Liss, leave-one-out over the labelled exams (GG known; csPCa = GG >= 2): every encoder that needs
          statistics (content mean / std, RSIrs-stat level edges) is fitted on the other exams only; the record
          encoder is best_sota's (level edges from the PI-CAI database candidates). Patient vote = (csPCa neighbours
          among the k = 5 nearest + prior) / (k + 1). Variants: record; record + T2/ADC/HBV content; record + RSIrs;
          record + content + RSIrs; RSIrs only; max-RSIrs scalar (no HV). Paired bootstrap vs record only.
          Shortcut check: share of the 5 neighbours from the same acquisition batch (PDS68xx cohort = the 2023-24
          series with b 0/600/1200/1800, where all GG0 exams are) vs the base rate.
          Cross-dataset: Liss candidates (record + T2/ADC/HBV content, no RSIrs) queried against the PI-CAI database
          (all 1,500 exams' best_sota candidates from fold 0's item set), zone-filtered 40-NN TP vote with prior
          (the CV T7 setting), content standardised with the PI-CAI database statistics; patient score = max
          candidate score; vs best_sota's own Liss score (round 2), paired bootstrap.
Outputs in /data/hvdb/liss (nothing identifying: study codes only).

  python scripts/hvdb_liss_rsi.py items|rsi|feats|eval
"""
import argparse
import csv
import json
import os
import pickle
import sys
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
W = "/data/liss_work"
R2 = f"{W}/r2"
OUT = "/data/hvdb/liss"
KEYMAP = f"{W}/r3/keymap_meanfr.json"


def load_slices():
    from mri_hdc import data as D
    d = D.load_slices(f"{R2}/slices.npz")
    d["adc_raw"] = np.load(f"{R2}/slices_adc_raw.npy", mmap_mode="r")
    return d


def case_rows(d):
    idx = {}
    for i in np.lexsort((d["slice_z"], d["study_id"])):
        idx.setdefault(int(d["study_id"][i]), []).append(int(i))
    return {k: np.array(v) for k, v in idx.items()}


def items(a):
    import apply_final as AF
    from mri_hdc import extraction as X
    from mri_hdc.pipeline import ensemble_maps, load_config
    cfg = load_config(a.config)
    d = load_slices()
    cfg["_ext_resnet"] = f"{R2}/slices_resnet_l2.npy"
    cfg["_ext_features"] = ""
    test = AF.member_maps(cfg, d, len(d["study_id"]))
    ref = ensemble_maps(cfg, "final")["val"]
    ext = X.extract(test, ref, {**cfg["extraction"], "empty_fallback": True}, d, cfg["run"]["workers"])
    saved = {k: sorted(tuple(m[:5]) for m, _ in c) for k, _, c in pickle.load(open(f"{R2}/eval_meanfr/cases.pkl", "rb"))["candidates"]}
    km = json.load(open(KEYMAP))
    sid2key = {v["study_id"]: k for k, v in km.items()}
    same = all(sorted(tuple(c["mask"][:5]) for c in ext[s][0]) == saved[sid2key[s]] for s in ext)
    os.makedirs(OUT, exist_ok=True)
    pickle.dump({"ext": {s: ([{k: c[k] for k in ("conf", "feats", "mask")} for c in cands], shape)
                         for s, (cands, shape) in ext.items()}, "same_as_round2": bool(same)},
                open(f"{OUT}/items.pkl", "wb"))
    print("exams", len(ext), "candidates", sum(len(c) for c, _ in ext.values()), "same as round 2:", same)


def _rsi(args):
    key, series = args
    import SimpleITK as sitk
    import external_liss as EL
    from mri_hdc import data as D
    from skimage.transform import resize
    t2 = sitk.ReadImage(f"{R2}/nnunet_in/{key}_0000.nii.gz", sitk.sitkFloat32)
    gl = D.read_anatomy("", key, t2, seg_dir=f"{R2}/seg")[0]
    name = "meanFwdRev_RSIrs" if os.path.exists(os.path.join(series, "meanFwdRev_RSIrs.mat")) else "RSIrs"
    rs = D.on_grid(EL.to_sitk(EL.vol(series, name)), t2, False).astype(np.float32)
    y0, y1, x0, x1 = D.square_box(gl, 0.25, gl.shape)
    area = (y1 - y0) * (x1 - x0)
    kept = [z for z in range(gl.shape[0]) if gl[z, y0:y1, x0:x1].sum() >= 0.02 * area]
    raw = np.stack([resize(rs[z, y0:y1, x0:x1], (96, 96), order=1, preserve_range=True, anti_aliasing=True)
                    for z in kept]).astype(np.float32)
    nz = D.normalise(rs, gl)
    norm = np.stack([resize(nz[z, y0:y1, x0:x1], (96, 96), order=1, preserve_range=True, anti_aliasing=True)
                     for z in kept]).astype(np.float32)
    return key, {"raw": raw, "norm": norm, "source": name}


def rsi(a):
    km = json.load(open(KEYMAP))
    with get_context("fork").Pool(12) as p:
        res = dict(p.map(_rsi, [(k, v["series"]) for k, v in km.items()]))
    d = load_slices()
    rows = case_rows(d)
    out = {}
    for k, v in km.items():
        s = v["study_id"]
        if s in rows:
            assert len(rows[s]) == len(res[k]["raw"]), (k, len(rows[s]), len(res[k]["raw"]))
            out[s] = res[k]
    pickle.dump(out, open(f"{OUT}/rsi.pkl", "wb"))
    print("RSIrs on crop grid:", len(out), "exams; sources", sorted({v['source'] for v in out.values()}))


def feats(a):
    import torch
    import torch.nn.functional as F
    from scipy import ndimage
    from torchvision.models import ResNet18_Weights, resnet18
    torch.set_num_threads(a.threads)
    d = load_slices()
    rows = case_rows(d)
    R = pickle.load(open(f"{OUT}/rsi.pkl", "rb"))
    it = pickle.load(open(f"{OUT}/items.pkl", "rb"))
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()

    def fmaps(img):  # (Z, C, 96, 96) -> (Z, C, 128, 28, 28)
        out = []
        with torch.no_grad():
            for c in range(img.shape[1]):
                x = torch.from_numpy(img[:, c:c + 1].astype(np.float32)).expand(-1, 3, -1, -1)
                x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
                x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
                out.append(F.avg_pool2d(m.layer2(m.layer1(x)), 3, 1, 1).numpy())
        return np.stack(out, 1)

    def pool(FM, K):
        h, S = 28, 96
        core = ndimage.binary_erosion(K, np.ones((1, 3, 3), bool))
        core = core if core.any() else K
        C = FM.shape[1] * FM.shape[2]
        acc, n, mx = np.zeros(C), 0.0, np.full(C, -np.inf)
        for j in np.where(K.any((1, 2)))[0]:
            ys, xs = np.nonzero(K[j])
            w = np.bincount(((ys + 0.5) * h / S).astype(int) * h + ((xs + 0.5) * h / S).astype(int), minlength=h * h)
            u = np.nonzero(w)[0]
            f = FM[j].reshape(C, h * h)
            acc += f[:, u] @ w[u]
            n += w.sum()
            if core[j].any():
                cy, cx = np.nonzero(core[j])
                mx = np.maximum(mx, f[:, np.unique(((cy + 0.5) * h / S).astype(int) * h + ((cx + 0.5) * h / S).astype(int))].max(-1))
        mean = (acc / n).reshape(FM.shape[1], -1)
        return np.concatenate([mean, mx.reshape(FM.shape[1], -1)], 1)  # (channels, 256)

    def stats(v):
        return [float(v.max()), float(np.percentile(v, 90)), float(v.mean())]

    out = {}
    for s, (cands, shape) in it["ext"].items():
        r = rows[s]
        img = np.concatenate([np.asarray(d["images"][r], np.float32), R[s]["norm"][:, None]], 1)
        FM = fmaps(img)
        gl = np.asarray(d["gland_mask"][r]) > 0
        top = max(cands, key=lambda c: c["conf"]) if cands else None
        if top is not None:
            K = np.zeros(int(np.prod(shape)), bool)
            K[top["mask"]] = True
            K = K.reshape(shape)
        else:
            K = gl
        allc = []
        for c in cands:
            Kc = np.zeros(int(np.prod(shape)), bool)
            Kc[c["mask"]] = True
            allc.append(pool(FM, Kc.reshape(shape))[:3].ravel())
        out[s] = {"region": pool(FM, K), "gland": pool(FM, gl), "rsi_region": stats(R[s]["raw"][K]),
                  "rsi_gland": stats(R[s]["raw"][gl]), "has_cand": top is not None,
                  "record": top["feats"] if top is not None else None, "conf": top["conf"] if top is not None else 0.0,
                  "zone": top["feats"]["zone"] if top is not None else 0, "cand_content": allc,
                  "cand_feats": [c["feats"] for c in cands]}
        print(s, len(cands), "candidates", flush=True)
    pickle.dump(out, open(f"{OUT}/feats.pkl", "wb"))


def to_picai(x):
    """Liss pooled content is channel-major [ch][mean 128, max 128]; the PI-CAI items (hvdb_build.content) are
    [means of the 3 channels, maxes of the 3 channels]. Reorder before comparing with PI-CAI items."""
    x = np.asarray(x).reshape(3, 256)
    return np.concatenate([x[:, :128].ravel(), x[:, 128:].ravel()])


def evaluate(a):
    import hvdb_eval as V
    from mri_hdc import hvdb as H, rescorer as RS
    from mri_hdc.memory import LevelEncoder, bundle
    from mri_hdc.pipeline import load_config
    from sklearn.metrics import roc_auc_score
    cfg = load_config(a.config)
    fields = RS.NUM + list(cfg["rescorer"].get("extra_fields", []))
    Fe = pickle.load(open(f"{OUT}/feats.pkl", "rb"))
    km = json.load(open(KEYMAP))
    sid2pds = {v["study_id"]: "PDS" + k.split("_")[1] for k, v in km.items()}
    lab = {r["pds"]: r for r in csv.DictReader(open(f"{W}/labels_deid.csv"))}
    S = sorted(s for s in Fe if lab.get(sid2pds[s], {}).get("gg", "") not in ("", None))
    y = np.array([int(float(lab[sid2pds[s]]["gg"]) >= 2) for s in S])
    batch = np.array([sid2pds[s].startswith("PDS68") for s in S])
    print(f"labelled exams {len(S)}, csPCa {y.sum()}, batch PDS68xx {batch.sum()} (GG0 in batch: "
          f"{int(((y == 0) & batch).sum())}/{int((y == 0).sum())})")
    # record encoder: best_sota's (level edges from the PI-CAI database candidates of fold 0's item set, all exams)
    meta = pickle.load(open(os.path.join(a.items, "fixed.pkl"), "rb"))
    pic = pickle.load(open(os.path.join(a.items, "fold0.pkl"), "rb"))
    PF = V.Fold(0, pic, meta, fields)
    dbp = np.where(np.isin(PF.role, ["db", "query"]) & (PF.kind == "cand"))[0]
    re = H.record_encoder(a.D, fields, [PF.feats[i] for i in dbp])
    no_rec = {f: 0.0 for f in fields}
    no_rec["zone"] = 0
    rec_bits = H.encode_record(re, [Fe[s]["record"] or no_rec for s in S])
    content = np.stack([Fe[s]["region"][:3].ravel() for s in S])            # T2W / ADC / HBV, 768
    rsi_cnn = np.stack([Fe[s]["region"][3] for s in S])                     # RSIrs channel, 256
    rsi_st = np.array([Fe[s]["rsi_region"] + Fe[s]["rsi_gland"] for s in S])  # 6 stats
    max_rsi = rsi_st[:, 3]  # max RSIrs in our gland (scalar baseline)
    n, k = len(S), a.k
    rng = np.random.default_rng(1)
    stat_keys = rng.integers(0, 2, (rsi_st.shape[1], a.D), dtype=np.uint8)
    tie = rng.integers(0, 2, a.D, dtype=np.uint8)

    def loo_bits(i, tr):
        """HVs of all exams for test exam i, encoders fitted on the training exams tr."""
        ce = H.ContentEncoder(768, a.D).fit(content[tr])
        cr = H.ContentEncoder(256, a.D, seed=H.RP_SEED + 7).fit(rsi_cnn[tr])
        parts = []
        for j in range(rsi_st.shape[1]):
            L = LevelEncoder(a.D, 16, np.random.default_rng(100 + j)).fit(rsi_st[tr, j])
            parts.append(L.encode(rsi_st[:, j]) ^ stat_keys[j])
        rs_stats = bundle(parts, tie)
        return {"record": rec_bits, "content": ce.encode(content), "rsi": np.concatenate([cr.encode(rsi_cnn), rs_stats], 1)}

    variants = {"record": ["record"], "record+content": ["record", "content"], "record+RSIrs": ["record", "rsi"],
                "record+content+RSIrs": ["record", "content", "rsi"], "RSIrs only": ["rsi"], "content only": ["content"]}
    votes = {v: np.zeros(n) for v in variants}
    same_batch = {v: [] for v in variants}
    for i in range(n):
        tr = np.array([j for j in range(n) if j != i])
        B = loo_bits(i, tr)
        prior = y[tr].mean()
        for v, comp in variants.items():
            P = H.pack(np.concatenate([B[c] for c in comp], 1))
            dist = H.HammingIndex(P[tr]).dist(P[i:i + 1])[0].astype(float)
            nn = tr[np.argsort(dist, kind="stable")[:k]]
            votes[v][i] = (y[nn].sum() + prior) / (k + 1)
            same_batch[v].append(np.mean(batch[nn] == batch[i]))
    scores = {**votes, "max RSIrs (scalar)": max_rsi}
    base_batch = np.mean([np.mean(batch[np.arange(n) != i] == batch[i]) for i in range(n)])
    res = {"n": int(n), "n_pos": int(y.sum()), "k": k, "base_same_batch": float(base_batch), "rows": {}}
    B_ = 2000
    draws = [rng.integers(0, n, n) for _ in range(B_)]
    ok = [dr for dr in draws if 0 < y[dr].sum() < n]
    for v, sc in scores.items():
        auc = roc_auc_score(y, sc)
        bs = np.array([roc_auc_score(y[dr], sc[dr]) for dr in ok])
        dif = np.array([roc_auc_score(y[dr], sc[dr]) - roc_auc_score(y[dr], votes["record"][dr]) for dr in ok])
        res["rows"][v] = {"auroc": float(auc), "ci95": np.percentile(bs, [2.5, 97.5]).tolist(),
                          "diff_vs_record": float(auc - roc_auc_score(y, votes["record"])),
                          "diff_ci95": np.percentile(dif, [2.5, 97.5]).tolist(),
                          "same_batch_top5": float(np.mean(same_batch[v])) if v in same_batch else None}
        print(v, {kk: (round(x, 3) if isinstance(x, float) else x) for kk, x in res["rows"][v].items()}, flush=True)
    # ---------------- cross-dataset: Liss candidates vs the PI-CAI database (no RSIrs)
    Sall = sorted(Fe)
    pc = PF.cfeat[:, :768]
    ce = H.ContentEncoder(768, a.D).fit(pc[np.isin(PF.role, ["db", "query"])])
    Pdb = {"record": H.pack(H.encode_record(re, [PF.feats[i] for i in dbp])), "content": H.pack(ce.encode(pc[dbp]))}
    Pdb["record+content"] = np.concatenate([Pdb["content"], Pdb["record"]], 1)
    yd, zd, prior = PF.tp[dbp].astype(float), PF.zone[dbp], float(PF.tp[dbp].mean())
    cross = {}
    for v in ("record", "record+content"):
        sc = {}
        for s in Sall:
            cf = Fe[s]["cand_feats"]
            if not cf:
                sc[s] = 0.0
                continue
            Pq_rec = H.pack(H.encode_record(re, cf))
            Pq = Pq_rec if v == "record" else np.concatenate([H.pack(ce.encode(np.stack([to_picai(x) for x in Fe[s]["cand_content"]]))), Pq_rec], 1)
            dist = H.HammingIndex(Pdb[v]).dist(Pq).astype(float)
            sc[s] = float(V.knn_scores(dist, yd, np.array([f["zone"] for f in cf]), zd, 40, prior).max())
        cross[v] = sc
    bs_ref = {int(r["study_id"]): float(r["score"]) for r in csv.DictReader(open(f"{R2}/eval_meanfr/scores.csv"))}
    ref = np.array([bs_ref[s] for s in S])
    res["cross"] = {"best_sota_round2": {"auroc": float(roc_auc_score(y, ref)),
                                         "ci95": np.percentile([roc_auc_score(y[dr], ref[dr]) for dr in ok], [2.5, 97.5]).tolist()}}
    for v, sc in cross.items():
        x = np.array([sc[s] for s in S])
        dif = np.array([roc_auc_score(y[dr], x[dr]) - roc_auc_score(y[dr], ref[dr]) for dr in ok])
        res["cross"][v] = {"auroc": float(roc_auc_score(y, x)),
                           "ci95": np.percentile([roc_auc_score(y[dr], x[dr]) for dr in ok], [2.5, 97.5]).tolist(),
                           "diff_vs_best_sota": float(roc_auc_score(y, x) - roc_auc_score(y, ref)),
                           "diff_ci95": np.percentile(dif, [2.5, 97.5]).tolist()}
        print("cross", v, res["cross"][v], flush=True)
    print("cross best_sota", res["cross"]["best_sota_round2"])
    json.dump(res, open(f"{OUT}/rsi_results.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["items", "rsi", "feats", "eval"])
    ap.add_argument("--config", default="configs/sota/best_sota.yaml")
    ap.add_argument("--items", default="/data/hvdb/items")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--D", type=int, default=2048)
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    {"items": items, "rsi": rsi, "feats": feats, "eval": evaluate}[a.stage](a)
