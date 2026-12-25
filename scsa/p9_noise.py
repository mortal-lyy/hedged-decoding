# -*- coding: utf-8 -*-
"""V2.3: wrong-candidate injection.

With probability p per question, pick a random distractor node (not gold, not seed) and boost its incident edge scores
to 0.95 * max score, i.e. a confidently wrong candidate ranked inside the top handful. Rebuild the hypothesis set on
the same graph with the corrupted scores, select with a trained checkpoint, and compare against Top-K: recall, plus the
rate at which distractor edges actually enter the selected evidence (error amplification).

python p9_noise.py --pkl ... --scores ... --ckpt ... --ps 0 0.1 0.2 0.3
"""
import argparse, json, os, pickle, subprocess, time
import numpy as np
import torch

from lhd_train import LHD, include_mask

KS = (25, 50, 100)
PY = r"C:\Users\user\.conda\envs\kcirec\python.exe"
LHD_BUILD = r"C:\Users\user\scsa\lhd_build.py"


def corrupt(recs, scores, p, rng):
    sc2, distract = {}, {}
    for r in recs:
        s = scores.get(r["id"])
        if s is None: continue
        s = np.asarray(s, dtype=np.float32).copy()
        if p > 0 and rng.random() < p and len(s):
            h = np.asarray(r["h"]); t = np.asarray(r["t"])
            gold_nodes = set()
            gm = np.asarray(r.get("gold_mask", np.zeros(len(s))))
            for e in np.nonzero(gm)[0]:
                gold_nodes.add(int(h[e])); gold_nodes.add(int(t[e]))
            seeds = set(int(x) for x in r.get("seed_ids", []))
            nodes = np.unique(np.concatenate([h, t]))
            ok = [int(v) for v in nodes if int(v) not in gold_nodes and int(v) not in seeds]
            if ok:
                v = int(rng.choice(ok))
                eidx = [e for e in range(len(s)) if h[e] == v or t[e] == v]
                if eidx:
                    thr = 0.95 * float(s.max()) if s.max() > 0 else 1.0
                    s[eidx] = np.maximum(s[eidx], thr)
                    distract[r["id"]] = (v, set(int(e) for e in np.nonzero(gm)[0]))
        sc2[r["id"]] = s
    return sc2, distract


@torch.no_grad()
def evaluate(feats, sc2, recs_orig, distract, ck, device):
    d_h, d_q = len(ck["mu"]), len(ck["qmu"])
    drop = list(ck.get("drop_feats", []) or [])
    model = LHD(d_h, d_q, ck["hid"], ck["use_temp"], ck.get("structured", False)).to(device)
    model.load_state_dict(ck["state"]); model.eval()
    mu, sd, qmu, qsd = [torch.from_numpy(ck[k]).to(device) for k in ("mu", "sd", "qmu", "qsd")]
    eps = float(ck.get("eps", 0.0))
    acc = {K: {"lhd": [], "topk": [], "lhd_d": [], "topk_d": []} for K in KS}
    for qid, r in recs_orig.items():
        q = feats.get(qid); s = sc2.get(qid)
        if q is None or s is None or not q.get("hyps"): continue
        gold_new = set(int(t) for t in q["gold"]); ng = int(r.get("gold_mask").sum() if hasattr(r.get("gold_mask"), "sum") else 0)
        if ng == 0: continue
        dv = None; d_edges = set()
        if qid in distract:
            dv, d_edges = distract[qid]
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
        topk = [int(i) for i in np.argsort(-s)]
        for K in KS:
            for st, o in (("lhd", order), ("topk", topk)):
                sel = list(o[:K]); seen = set(sel)
                if len(sel) < K:
                    for i in np.argsort(-s):
                        if len(sel) >= K: break
                        if int(i) not in seen: sel.append(int(i)); seen.add(int(i))
                hit = sum(1 for t in sel[:K] if t in gold_new)
                acc[K][st].append(hit / ng)
                if d_edges:
                    acc[K][st + "_d"].append(float(any(t in d_edges for t in sel[:K])))
    out = {str(K): {st: float(np.mean(v)) for st, v in d.items() if v} for K, d in acc.items()}
    out["n"] = len(acc[50]["lhd"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--rank-scores", default=None)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ps", nargs="+", type=float, default=[0.0, 0.1, 0.2, 0.3])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--tmp", default=r"D:\scsa_work\runs\ext\noise")
    ap.add_argument("--out", default=r"D:\scsa_work\runs\ext\p9_noise.json")
    args = ap.parse_args()
    os.makedirs(args.tmp, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recs = pickle.load(open(args.pkl, "rb")); scores = pickle.load(open(args.scores, "rb"))
    recs_orig = {r["id"]: r for r in recs}
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    print(f"questions={len(recs_orig)} ckpt dims=({len(ck['mu'])},{len(ck['qmu'])})", flush=True)
    res = {}
    for p in args.ps:
        t0 = time.time()
        rng = np.random.default_rng(args.seed)
        sc2, distract = corrupt(recs, scores, p, rng)
        scp = os.path.join(args.tmp, f"scores_p{p}.pkl"); pickle.dump(sc2, open(scp, "wb"), protocol=4)
        fp = os.path.join(args.tmp, f"feats_p{p}.pkl")
        cmd = [PY, LHD_BUILD, "--pkl", args.pkl, "--scores", scp, "--out", fp, "--m", "20", "--workers", "6"]
        if args.rank_scores: cmd += ["--rank-scores", args.rank_scores]
        subprocess.run(cmd, check=True, cwd=r"C:\Users\user\scsa")
        feats = pickle.load(open(fp, "rb"))
        r = evaluate(feats, sc2, recs_orig, distract, ck, device)
        r["corrupted_frac"] = len(distract) / max(1, len(recs_orig))
        res[str(p)] = r
        print(f"p={p:.2f} corrupted={r['corrupted_frac']:.2f} | " +
              " ".join(f"K={K}: lhd={r[str(K)]['lhd']:.3f} topk={r[str(K)]['topk']:.3f} lhd_distr={r[str(K)].get('lhd_d', float('nan')):.3f} topk_distr={r[str(K)].get('topk_d', float('nan')):.3f}"
                       for K in KS) + f" | {time.time()-t0:.0f}s", flush=True)
        json.dump(res, open(args.out, "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
