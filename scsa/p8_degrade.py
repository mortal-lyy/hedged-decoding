# -*- coding: utf-8 -*-
"""V2.2: candidate-graph degradation.

Keep the top-N edges per question (by base scorer), rebuild the hypothesis set on the truncated graph with the same
lhd_build recipe (base scores + optional ranker scores, both truncated the same way), then select with a trained
checkpoint and compare against Top-K on the same truncated graph. Absolute recall uses the ORIGINAL gold count, so
gold edges dropped by truncation are counted as misses; gold_kept reports how much gold survives.

python p8_degrade.py --pkl D:\scsa_work\data\proc\test_sub400.pkl --scores ... --ckpt ... --ns 100 200 500 1000 0
"""
import argparse, json, os, pickle, subprocess, sys, time
from collections import defaultdict
import numpy as np
import torch

from lhd_train import LHD, include_mask

KS = (25, 50, 100)
PY = r"C:\Users\user\.conda\envs\kcirec\python.exe"
LHD_BUILD = r"C:\Users\user\scsa\lhd_build.py"


def truncate(recs, scores, rank, N):
    recs2, sc2, rk2 = [], {}, ({} if rank is not None else None)
    for r in recs:
        s = scores.get(r["id"])
        if s is None: continue
        s = np.asarray(s); ne = len(s)
        keep = np.arange(ne) if (N <= 0 or N >= ne) else np.sort(np.argsort(-s)[:N])
        r2 = dict(r)
        for k in ("h", "t"):
            r2[k] = np.asarray(r[k], dtype=np.int64)[keep]
        if "gold_mask" in r:
            r2["gold_mask"] = np.asarray(r["gold_mask"])[keep]
        recs2.append(r2); sc2[r["id"]] = s[keep]
        if rank is not None and r["id"] in rank:
            rk2[r["id"]] = np.asarray(rank[r["id"]])[keep]
    return recs2, sc2, rk2


@torch.no_grad()
def evaluate(feats, sc2, recs_orig, ck, device):
    d_h, d_q = len(ck["mu"]), len(ck["qmu"])
    drop = list(ck.get("drop_feats", []) or [])
    model = LHD(d_h, d_q, ck["hid"], ck["use_temp"], ck.get("structured", False)).to(device)
    model.load_state_dict(ck["state"]); model.eval()
    mu, sd, qmu, qsd = [torch.from_numpy(ck[k]).to(device) for k in ("mu", "sd", "qmu", "qsd")]
    eps = float(ck.get("eps", 0.0))
    tot = {k: {st: 0.0 for st in ("lhd", "topk")} for k in KS}
    surv = {k: {"lhd": [], "topk": []} for k in KS}
    keep_frac = []; nq = 0
    for qid, r in recs_orig.items():
        og = np.asarray(r.get("gold_mask", np.zeros(0)))
        ng0 = int(og.sum())
        if ng0 == 0 or qid not in sc2: continue
        nq += 1
        q = feats.get(qid); s = np.asarray(sc2[qid])
        if q and q["hyps"]:
            gold_new = set(int(t) for t in q["gold"]); ng1 = len(gold_new)
            keep_frac.append(ng1 / ng0)
            X = np.stack([h["feats"] for h in q["hyps"]]).astype(np.float32)
            qf = np.asarray(q["qfeats"], dtype=np.float32)
            tid_index, rows, cols, vals = {}, [], [], []
            for j, h in enumerate(q["hyps"]):
                for t in h["tids"]:
                    i = tid_index.setdefault(t, len(tid_index)); rows.append(i); cols.append(j); vals.append(1.0 / max(1, len(h["tids"])))
            M = torch.zeros(len(tid_index), len(q["hyps"]))
            if rows: M[rows, cols] = torch.tensor(vals)
            U = torch.tensor(sorted(tid_index, key=tid_index.get), dtype=torch.long)
            Xt = torch.from_numpy(X).to(device)
            if drop: Xt[:, drop] = 0.0
            w, _, _ = model((Xt - mu) / sd, (torch.from_numpy(qf).to(device) - qmu) / qsd, Xt)
            m = include_mask(w, eps)
            g = (M.to(device) @ (w * m)).cpu().numpy()
            keep = np.nonzero(g > 0)[0]
            order = [int(U[i]) for i in keep[np.argsort(-g[keep])]]
        else:
            keep_frac.append(0.0); ng1 = 0; gold_new = set(); order = []
        topk = [int(i) for i in np.argsort(-s)]
        for K in KS:
            for st, o in (("lhd", order), ("topk", topk)):
                sel = list(o[:K]); seen = set(sel)
                if len(sel) < K:
                    for i in np.argsort(-s):
                        if len(sel) >= K: break
                        if int(i) not in seen: sel.append(int(i)); seen.add(int(i))
                hit = sum(1 for t in sel[:K] if t in gold_new)
                tot[K][st] += hit / ng0
                if ng1: surv[K][st].append(hit / ng1)
    out = {}
    for K in KS:
        out[K] = dict(lhd_abs=tot[K]["lhd"] / max(1, nq), topk_abs=tot[K]["topk"] / max(1, nq),
                      lhd_surv=float(np.mean(surv[K]["lhd"])) if surv[K]["lhd"] else float("nan"),
                      topk_surv=float(np.mean(surv[K]["topk"])) if surv[K]["topk"] else float("nan"))
    out["gold_kept"] = float(np.mean(keep_frac)) if keep_frac else float("nan"); out["n"] = nq
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--rank-scores", default=None)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ns", nargs="+", type=int, default=[100, 200, 500, 1000, 0])
    ap.add_argument("--m", type=int, default=20)
    ap.add_argument("--tmp", default=r"D:\scsa_work\runs\ext\degrade")
    ap.add_argument("--out", default=r"D:\scsa_work\runs\ext\p8_degrade.json")
    args = ap.parse_args()
    os.makedirs(args.tmp, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recs = pickle.load(open(args.pkl, "rb")); scores = pickle.load(open(args.scores, "rb"))
    rank = pickle.load(open(args.rank_scores, "rb")) if args.rank_scores else None
    recs_orig = {r["id"]: r for r in recs}
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    print(f"questions={len(recs_orig)} ckpt dims=({len(ck['mu'])},{len(ck['qmu'])}) rank={'yes' if rank else 'no'}", flush=True)
    res = {}
    for N in args.ns:
        t0 = time.time()
        recs2, sc2, rk2 = truncate(recs, scores, rank, N)
        pk2 = os.path.join(args.tmp, f"pkl_n{N}.pkl"); sc2p = os.path.join(args.tmp, f"scores_n{N}.pkl")
        pickle.dump(recs2, open(pk2, "wb"), protocol=4); pickle.dump(sc2, open(sc2p, "wb"), protocol=4)
        fp = os.path.join(args.tmp, f"feats_n{N}.pkl")
        cmd = [PY, LHD_BUILD, "--pkl", pk2, "--scores", sc2p, "--out", fp, "--m", str(args.m), "--workers", "6"]
        if rank is not None:
            rkp = os.path.join(args.tmp, f"rank_n{N}.pkl"); pickle.dump(rk2, open(rkp, "wb"), protocol=4)
            cmd += ["--rank-scores", rkp]
        subprocess.run(cmd, check=True, cwd=r"C:\Users\user\scsa")
        feats = pickle.load(open(fp, "rb"))
        r = evaluate(feats, sc2, recs_orig, ck, device)
        res[str(N)] = r
        print(f"N={N:5d} gold_kept={r['gold_kept']:.3f} | " +
              " ".join(f"K={K}: lhd_abs={r[K]['lhd_abs']:.3f} topk_abs={r[K]['topk_abs']:.3f} gap={r[K]['lhd_abs']-r[K]['topk_abs']:+.3f}"
                       for K in KS) + f" | {time.time()-t0:.0f}s", flush=True)
        json.dump(res, open(args.out, "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
