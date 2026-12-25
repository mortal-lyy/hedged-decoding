# -*- coding: utf-8 -*-
"""S2.2: hypothesis-construction sweep (n_prior x m) on a validation split.

Rebuilds the hypothesis set with lhd_build for each config, then reports coverage and recall with a fixed
checkpoint (weights trained on the default config; the trend is indicative, any adopted config is retrained).

python p17_structure_sweep.py --pkl ... --scores ... --rank-scores ... --ckpt ... --configs 3:20,5:20,8:20 --out ...
"""
import argparse, json, os, pickle, subprocess
import numpy as np
import torch

from p10_sens import eval_eps

PY = r"C:\Users\user\.conda\envs\kcirec\python.exe"
BUILD = r"C:\Users\user\scsa\lhd_build.py"
KS = (25, 50, 100)


def coverage(feats):
    n = max(1, len(feats))
    hyps = [len(q.get("hyps") or []) for q in feats.values()]
    aih = [1.0 if q.get("ans_in_hyps") else 0.0 for q in feats.values()]
    gth = []
    for q in feats.values():
        gold = set(int(t) for t in q.get("gold") or [])
        gth.append(1.0 if any(int(t) in gold for h in q.get("hyps") or [] for t in h["tids"]) else 0.0)
    return dict(n=len(feats), hyps_q=float(np.mean(hyps)) if hyps else 0.0,
                ans_in_hyps=float(np.mean(aih)) if aih else 0.0,
                gold_triple_in_hyp=float(np.mean(gth)) if gth else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--scores", required=True)
    ap.add_argument("--rank-scores", default=None); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--configs", required=True, help="comma list of n_prior:m")
    ap.add_argument("--tmp", default=r"D:\scsa_work\runs\ext\sweep")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.tmp, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scores = pickle.load(open(args.scores, "rb"))
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    eps0 = float(ck.get("eps", 0.01))
    out = {}
    for cfg in args.configs.split(","):
        npr, m = [int(x) for x in cfg.split(":")]
        fp = os.path.join(args.tmp, f"feats_np{npr}_m{m}.pkl")
        cmd = [PY, BUILD, "--pkl", args.pkl, "--scores", args.scores, "--out", fp,
               "--m", str(m), "--n-prior", str(npr), "--workers", "6"]
        if args.rank_scores: cmd += ["--rank-scores", args.rank_scores]
        subprocess.run(cmd, check=True, cwd=r"C:\Users\user\scsa")
        feats = pickle.load(open(fp, "rb"))
        cov = coverage(feats)
        r = eval_eps(feats, scores, ck, device, [eps0])
        row = dict(n_prior=npr, m=m, **cov,
                   rec25=r[f"{eps0}|25"], rec50=r[f"{eps0}|50"], rec100=r[f"{eps0}|100"], n_eval=r["n"])
        out[f"np{npr}_m{m}"] = row
        print(f"np={npr} m={m}: hyps/q={row['hyps_q']:.1f} ans_in={row['ans_in_hyps']:.3f} "
              f"gold_in={row['gold_triple_in_hyp']:.3f} rec50={row['rec50']:.4f} "
              f"rec25={row['rec25']:.4f} rec100={row['rec100']:.4f}", flush=True)
        json.dump(out, open(args.out, "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
