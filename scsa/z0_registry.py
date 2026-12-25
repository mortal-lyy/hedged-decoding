# -*- coding: utf-8 -*-
"""V0.1: artifact registry and consistency check.

For every recorded metrics file (metrics_<variant>_s<seed>.json) find the feature file that makes the checkpoint
reproduce the recorded recall@25/50/100, and print a consistent / inconsistent table plus a file inventory.

python z0_registry.py [--seeds 42 43 44] [--datasets gtsqa cwq webqsp] [--all-tags]
"""
import argparse, glob, json, os, pickle, time
from collections import defaultdict
import numpy as np
import torch

from lhd_train import LHD, include_mask

ROOT = r"D:\scsa_work\runs"
LHDDIR = os.path.join(ROOT, "lhd")
KS = (25, 50, 100)
TOL = 0.003


def scores_path(dataset, seed):
    if dataset == "gtsqa": return os.path.join(ROOT, f"scores_full_gte_test_s{seed}.pkl")
    if dataset == "cwq":   return os.path.join(ROOT, f"scores_cwq_test_s{seed}.pkl")
    if dataset == "webqsp": return os.path.join(ROOT, f"scores_webqsp_test_s{seed}.pkl")
    raise ValueError(dataset)


def feats_pool(dataset, seed):
    """all plausible feature files for this dataset/seed, priority order"""
    if dataset == "gtsqa":
        pri = []
        for p in (os.path.join(ROOT, f"lhd_feats_test_s{seed}.pkl"),
                  os.path.join(LHDDIR, f"feats_test_s{seed}.pkl"),
                  os.path.join(ROOT, f"feats_test_s{seed}.pkl"),
                  os.path.join(ROOT, "feats_test.pkl") if seed == 42 else None):
            if p and os.path.exists(p): pri.append(p)
        rest = sorted(glob.glob(os.path.join(ROOT, f"feats*_test_s{seed}.pkl")) +
                      glob.glob(os.path.join(LHDDIR, f"feats*_test_s{seed}.pkl")))
        rest = [p for p in rest if p not in pri and "_cwq" not in os.path.basename(p) and "_webqsp" not in os.path.basename(p)]
        return pri + rest
    if dataset == "cwq":
        return [p for p in (os.path.join(LHDDIR, f"featsU_cwq_test_s{seed}.pkl"),
                            os.path.join(LHDDIR, f"feats_cwq_test_s{seed}.pkl"),
                            os.path.join(ROOT, f"feats_cwq_test_s{seed}.pkl")) if os.path.exists(p)]
    return [p for p in (os.path.join(LHDDIR, f"featsU_webqsp_test_s{seed}.pkl"),
                        os.path.join(LHDDIR, f"feats_webqsp_test_s{seed}.pkl"),
                        os.path.join(ROOT, f"feats_webqsp_test_s{seed}.pkl")) if os.path.exists(p)]


def family_primary(tag, dataset, seed):
    """expected feats file for a variant tag (best guess), used first"""
    if dataset == "gtsqa":
        if tag.startswith("lhdU"): return os.path.join(LHDDIR, f"featsU_test_s{seed}.pkl")
        if tag.startswith("lhdL"): return os.path.join(LHDDIR, f"featsR_test_s{seed}.pkl")
        if tag.startswith("lhdR"): return os.path.join(LHDDIR, f"featsR_test_s{seed}.pkl")
        p = os.path.join(ROOT, f"lhd_feats_test_s{seed}.pkl")
        if os.path.exists(p): return p
        return os.path.join(LHDDIR, f"feats_test_s{seed}.pkl") if seed != 42 else os.path.join(ROOT, "feats_test.pkl")
    return feats_pool(dataset, seed)[0]


def prep(feats, scores):
    """tensorize once per feature file; skip questions without gold (metrics skip them too)"""
    items, dims = [], None
    for qid, q in feats.items():
        if qid not in scores: continue
        hy = q.get("hyps") or []
        if not hy: continue
        gold = q.get("gold") or []
        if not gold: continue
        X = np.stack([h["feats"] for h in hy]).astype(np.float32)
        qf = np.asarray(q["qfeats"], dtype=np.float32)
        dims = (X.shape[1], qf.shape[0])
        tid_index, rows, cols, vals = {}, [], [], []
        for j, h in enumerate(hy):
            n = len(h["tids"])
            for t in h["tids"]:
                i = tid_index.setdefault(t, len(tid_index)); rows.append(i); cols.append(j); vals.append(1.0 / max(1, n))
        M = torch.zeros(len(tid_index), len(hy))
        if rows: M[rows, cols] = torch.tensor(vals)
        U = torch.tensor(sorted(tid_index, key=tid_index.get), dtype=torch.long)
        items.append((qid, X, qf, M, U, len(gold), set(int(t) for t in gold)))
    return items, dims


@torch.no_grad()
def eval_pair(items, scores, ck, device):
    d_h, d_q = len(ck["mu"]), len(ck["qmu"])
    drop = list(ck.get("drop_feats", []) or [])
    model = LHD(d_h, d_q, ck["hid"], ck["use_temp"], ck.get("structured", False)).to(device)
    model.load_state_dict(ck["state"]); model.eval()
    mu, sd, qmu, qsd = [torch.from_numpy(ck[k]).to(device) for k in ("mu", "sd", "qmu", "qsd")]
    eps = float(ck.get("eps", 0.0))
    acc = {K: [] for K in KS}; gf = {K: [] for K in KS}
    for qid, X, qf, M, U, ng, gset in items:
        if X.shape[1] != d_h or qf.shape[0] != d_q:
            return None
        Xt = torch.from_numpy(X.copy()).to(device)
        if drop: Xt[:, drop] = 0.0
        qt = torch.from_numpy(qf).to(device)
        w, _, _ = model((Xt - mu) / sd, (qt - qmu) / qsd, Xt)
        m = include_mask(w, eps)
        g = (M.to(device) @ (w * m)).cpu().numpy()
        keep = np.nonzero(g > 0)[0]
        order = [int(U[i]) for i in keep[np.argsort(-g[keep])]]
        s = scores[qid]
        for K in KS:
            sel = order[:K]
            seen = set(sel)
            if len(sel) < K:
                for i in np.argsort(-s):
                    if len(sel) >= K: break
                    if int(i) not in seen: sel.append(int(i)); seen.add(int(i))
            hit = sum(1 for t in sel[:K] if t in gset)
            acc[K].append(hit / ng); gf[K].append(float(hit == ng))
    return {K: float(np.mean(acc[K])) for K in KS}, {K: float(np.mean(gf[K])) for K in KS}, len(acc[50])


def parse_metrics_name(name):
    """metrics_<tag>_s<seed>.json -> (tag, seed, dataset)"""
    if not name.startswith("metrics_") or not name.endswith(".json"): return None
    stem = name[len("metrics_"):-len(".json")]
    parts = stem.split("_s")
    if len(parts) < 2 or not parts[-1].isdigit(): return None
    tag, seed = "_s".join(parts[:-1]), int(parts[-1])
    dataset = "cwq" if "_cwq" in tag else ("webqsp" if "_webqsp" in tag else "gtsqa")
    if dataset != "gtsqa" and dataset in tag:
        tag = tag.replace(f"_{dataset}", "")
    return tag, seed, dataset


CORE = ("lhd", "lhdU", "lhdL", "lhdB", "lhdR", "lhdK25", "lhdK50", "lhdK100", "lhd_e2", "pol_p1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--datasets", nargs="+", default=["gtsqa", "cwq", "webqsp"])
    ap.add_argument("--all-tags", action="store_true", help="include ablations (aL_*, bB_*, f_*, lhd_e1..e6, n1400...)")
    ap.add_argument("--out", default=os.path.join(ROOT, "ext", "z0_registry.json"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cells = []
    for p in sorted(glob.glob(os.path.join(LHDDIR, "metrics_*.json"))):
        pm = parse_metrics_name(os.path.basename(p))
        if not pm: continue
        tag, seed, ds = pm
        if seed not in args.seeds or ds not in args.datasets: continue
        if not args.all_tags and tag not in CORE:
            continue
        cells.append(dict(tag=tag, seed=seed, ds=ds, metrics=p))
    print(f"{len(cells)} metrics cells to check", flush=True)

    cache_feats = {}; cache_scores = {}
    rows = []
    for ci, cell in enumerate(cells):
        tag, seed, ds = cell["tag"], cell["seed"], cell["ds"]
        mj = json.load(open(cell["metrics"]))
        rec = {K: mj["by_split"].get(f"{K}|ALL", {}).get("lhd") for K in KS}
        sp = scores_path(ds, seed)
        if not os.path.exists(sp):
            rows.append(dict(cell, status="scores_missing")); continue
        if sp not in cache_scores:
            t0 = time.time(); cache_scores[sp] = pickle.load(open(sp, "rb")); print(f"  loaded scores {os.path.basename(sp)} {time.time()-t0:.1f}s", flush=True)
        scores = cache_scores[sp]
        # checkpoint: strip dataset suffix from tag for the ckpt name
        ckname = f"{tag}_s{seed}.pt"
        if ds != "gtsqa": ckname = f"{tag}_{ds}_s{seed}.pt"
        ckp = os.path.join(LHDDIR, ckname)
        if not os.path.exists(ckp):
            rows.append(dict(cell, status="ckpt_missing", ckpt=ckp)); print(f"[{ci+1}/{len(cells)}] {ckname}: CKPT MISSING", flush=True); continue
        ck = torch.load(ckp, map_location="cpu", weights_only=False)
        if not {"mu", "sd", "qmu", "qsd", "state"} <= set(ck.keys()):
            rows.append(dict(cell, status="ckpt_not_lhd")); print(f"[{ci+1}/{len(cells)}] {ckname}: not an LHD checkpoint", flush=True); continue
        meta = dict(d_h=len(ck["mu"]), d_q=len(ck["qmu"]), hid=ck["hid"], use_temp=bool(ck["use_temp"]),
                    structured=bool(ck.get("structured", False)), eps=float(ck.get("eps", 0.0)),
                    drop=list(ck.get("drop_feats", []) or []))
        # candidate ordering: expected family file first, then the rest of the pool
        pool = feats_pool(ds, seed)
        prim = family_primary(tag, ds, seed)
        order = ([prim] if prim in pool else []) + [p for p in pool if p != prim]
        best = None
        tried = []
        for fp in order:
            if not os.path.exists(fp): continue
            if fp not in cache_feats:
                t0 = time.time()
                try:
                    fe = pickle.load(open(fp, "rb"))
                    items, dims = prep(fe, scores) if isinstance(fe, dict) else (None, None)
                except Exception as e:
                    print(f"  skip {os.path.basename(fp)}: {e}", flush=True)
                    items, dims = None, None
                cache_feats[fp] = (items, dims, os.path.getsize(fp))
                if dims: print(f"  prepped {os.path.basename(fp)} dims={dims} q={len(items)} {time.time()-t0:.1f}s", flush=True)
            items, dims, _ = cache_feats[fp]
            if not dims: continue
            if dims[0] != meta["d_h"] or dims[1] != meta["d_q"]: continue
            res = eval_pair(items, scores, ck, device)
            if res is None: continue
            r, g, n = res
            diff = max(abs(r[K] - rec[K]) for K in KS if rec[K] is not None)
            tried.append(dict(feats=os.path.relpath(fp, ROOT), r=r, g=g, n=n, maxdiff=float(diff)))
            if best is None or diff < best["maxdiff"]:
                best = tried[-1]
            if diff < TOL:
                break
        if best is None:
            rows.append(dict(cell, ckpt=os.path.relpath(ckp, ROOT), meta=meta, status="no_dim_match", tried=tried))
            print(f"[{ci+1}/{len(cells)}] {ckname}: no feature file with matching dims", flush=True)
        else:
            ok = best["maxdiff"] < TOL
            rows.append(dict(cell, ckpt=os.path.relpath(ckp, ROOT), meta=meta, status="consistent" if ok else "MISMATCH",
                             rec=rec, best=best, tried=tried))
            print(f"[{ci+1}/{len(cells)}] {ckname}: {rows[-1]['status']} feats={best['feats']} "
                  f"rec50 rec={rec[50]:.4f} got={best['r'][50]:.4f} maxdiff={best['maxdiff']:.4f}", flush=True)
        json.dump(rows, open(args.out, "w"), indent=1)

    # summary
    print("\n== registry summary")
    for r in rows:
        st = r["status"]
        tag, seed, ds = r["tag"], r["seed"], r["ds"]
        if st == "consistent":
            print(f"OK      {ds:6s} s{seed} {tag:16s} -> {r['best']['feats']}  r25/50/100={r['best']['r'][25]:.3f}/{r['best']['r'][50]:.3f}/{r['best']['r'][100]:.3f}")
        else:
            print(f"{st:8s}{ds:6s} s{seed} {tag:16s} " + (f"rec50={r.get('rec',{}).get(50)}" if "rec" in r else ""))
    json.dump(rows, open(args.out, "w"), indent=1)
    print("\nsaved", args.out)


if __name__ == "__main__":
    main()

