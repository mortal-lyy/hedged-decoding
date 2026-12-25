# -*- coding: utf-8 -*-
"""V2.4: hyperparameter sensitivity for the learned selector.

eps: inclusion threshold relative to max weight, swept at selection time (no rebuild).
m: candidates per structure, requires rebuilding the hypothesis set with lhd_build (the weight network is trained on
   m=20 features but the feature vector dims are unchanged, so the same checkpoint applies).

python p10_sens.py --mode eps|m|both --pkl ... --scores ... --ckpt ... [--rank-scores ...]
"""
import argparse, json, os, pickle, subprocess
from collections import defaultdict
import numpy as np
import torch

from lhd_train import LHD, include_mask

KS = (25, 50, 100)
PY = r"C:\Users\user\.conda\envs\kcirec\python.exe"
LHD_BUILD = r"C:\Users\user\scsa\lhd_build.py"


@torch.no_grad()
def eval_eps(feats, scores, ck, device, epss):
    model = LHD(len(ck["mu"]), len(ck["qmu"]), ck["hid"], ck["use_temp"], ck.get("structured", False)).to(device)
    model.load_state_dict(ck["state"]); model.eval()
    mu, sd, qmu, qsd = [torch.from_numpy(ck[k]).to(device) for k in ("mu", "sd", "qmu", "qsd")]
    drop = list(ck.get("drop_feats", []) or [])
    acc = {(e, K): [] for e in epss for K in KS}
    for qid, q in feats.items():
        if qid not in scores or not q.get("hyps"): continue
        gold = set(int(t) for t in q["gold"]); ng = len(gold)
        if ng == 0: continue
        X = torch.from_numpy(np.stack([h["feats"] for h in q["hyps"]])).to(device)
        if drop: X[:, drop] = 0.0
        qt = torch.from_numpy(np.asarray(q["qfeats"], dtype=np.float32)).to(device)
        w, _, _ = model((X - mu) / sd, (qt - qmu) / qsd, X)
        tid_index = {}
        for h in q["hyps"]:
            for t in h["tids"]: tid_index.setdefault(t, len(tid_index))
        U = torch.tensor(sorted(tid_index, key=tid_index.get), dtype=torch.long)
        M = torch.zeros(len(tid_index), len(q["hyps"]))
        for j, h in enumerate(q["hyps"]):
            for t in h["tids"]:
                M[tid_index[t], j] += 1.0 / max(1, len(h["tids"]))
        s = np.asarray(scores[qid])
        for e in epss:
            m = include_mask(w, e)
            g = (M.to(device) @ (w * m)).cpu().numpy()
            keep = np.nonzero(g > 0)[0]
            order = [int(U[i]) for i in keep[np.argsort(-g[keep])]]
            for K in KS:
                sel = order[:K]; seen = set(sel)
                if len(sel) < K:
                    for i in np.argsort(-s):
                        if len(sel) >= K: break
                        if int(i) not in seen: sel.append(int(i)); seen.add(int(i))
                hit = sum(1 for t in sel[:K] if t in gold)
                acc[(e, K)].append(hit / ng)
    return {f"{e}|{K}": float(np.mean(v)) for (e, K), v in acc.items()} | {"n": len(acc[(epss[0], 50)])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eps", "m", "both"], default="both")
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--rank-scores", default=None)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--feats", default=None, help="prebuilt feats for the eps sweep (m=20)")
    ap.add_argument("--epss", nargs="+", type=float, default=[0.0, 0.003, 0.01, 0.03, 0.1])
    ap.add_argument("--ms", nargs="+", type=int, default=[5, 10, 20, 30])
    ap.add_argument("--tmp", default=r"D:\scsa_work\runs\ext\sens")
    ap.add_argument("--out", default=r"D:\scsa_work\runs\ext\p10_sens.json")
    args = ap.parse_args()
    os.makedirs(args.tmp, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scores = pickle.load(open(args.scores, "rb"))
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    out = {}
    if args.mode in ("eps", "both") and args.feats:
        feats = pickle.load(open(args.feats, "rb"))
        out["eps"] = eval_eps(feats, scores, ck, device, args.epss)
        print("eps sweep:", json.dumps({k: round(v, 4) for k, v in out["eps"].items() if k.endswith("|50")}))
        json.dump(out, open(args.out, "w"), indent=1)
    if args.mode in ("m", "both"):
        eps0 = float(ck.get("eps", 0.01))
        for m in args.ms:
            fp = os.path.join(args.tmp, f"feats_m{m}.pkl")
            cmd = [PY, LHD_BUILD, "--pkl", args.pkl, "--scores", args.scores, "--out", fp, "--m", str(m), "--workers", "6"]
            if args.rank_scores: cmd += ["--rank-scores", args.rank_scores]
            subprocess.run(cmd, check=True, cwd=r"C:\Users\user\scsa")
            feats = pickle.load(open(fp, "rb"))
            r = eval_eps(feats, scores, ck, device, [eps0])
            out[f"m={m}"] = r
            print(f"m={m}: " + " ".join(f"K={K} rec={r[f'{eps0}|{K}']:.3f}" for K in KS))
            json.dump(out, open(args.out, "w"), indent=1)
    json.dump(out, open(args.out, "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
