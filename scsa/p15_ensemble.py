# -*- coding: utf-8 -*-
"""V3.6: weight-space ensembling.

Average the normalized hypothesis weights of several checkpoints (seeds of the same variant, or different variants on
the same feature space), then run one selection. Reports recall / gold-complete at K=25/50/100 versus the member
checkpoints on the same feature file.

python p15_ensemble.py --feats ... --scores ... --ckpts c1.pt,c2.pt,c3.pt --out ...
"""
import argparse, json, pickle
from collections import defaultdict
import numpy as np
import torch

from assemble import fill
from lhd_train import LHD, include_mask

KS = (25, 50, 100)


def norm_weights(model, ck, q, device):
    mu, sd, qmu, qsd = [torch.from_numpy(ck[k]).to(device) for k in ("mu", "sd", "qmu", "qsd")]
    drop = list(ck.get("drop_feats", []) or [])
    X = torch.from_numpy(np.stack([h["feats"] for h in q["hyps"]])).to(device)
    if drop: X[:, drop] = 0.0
    qf = torch.from_numpy(np.asarray(q["qfeats"], dtype=np.float32)).to(device)
    w, _, _ = model((X - mu) / sd, (qf - qmu) / qsd, X)
    m = include_mask(w, float(ck.get("eps", 0.0)))
    wn = (w * m).cpu().numpy()
    return wn / wn.sum() if wn.sum() > 0 else w.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--ckpts", required=True, help="comma-separated checkpoints; all must share feats dims")
    ap.add_argument("--out", default=r"D:\scsa_work\runs\ext\p15_ensemble.json")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats = pickle.load(open(args.feats, "rb")); scores = pickle.load(open(args.scores, "rb"))
    paths = [p.strip() for p in args.ckpts.split(",") if p.strip()]
    members = []
    for p in paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        model = LHD(len(ck["mu"]), len(ck["qmu"]), ck["hid"], ck["use_temp"], ck.get("structured", False)).to(device)
        model.load_state_dict(ck["state"]); model.eval()
        members.append((p, ck, model))
    acc = defaultdict(lambda: defaultdict(list))
    with torch.no_grad():
        for qid, q in feats.items():
            if qid not in scores or not q["hyps"]: continue
            gold = set(int(t) for t in q["gold"]); ng = len(gold)
            if ng == 0: continue
            W = [norm_weights(model, ck, q, device) for _, ck, model in members]
            s = scores[qid]
            variants = {f"m{i}": w for i, w in enumerate(W)}
            variants["ensemble"] = np.mean(W, axis=0)
            for tag, w in variants.items():
                g = defaultdict(float)
                for hi, h in enumerate(q["hyps"]):
                    for t in h["tids"]: g[t] += w[hi] / len(h["tids"])
                order = [int(t) for t, _ in sorted(g.items(), key=lambda kv: -kv[1])]
                for K in KS:
                    sel = set(fill(order, s, K)); hit = sum(1 for t in gold if t in sel)
                    acc[(tag, K)]["r"].append(hit / ng); acc[(tag, K)]["g"].append(float(hit == ng))
            acc[("topk", 50)]["r"].append(sum(1 for t in set(int(i) for i in np.argsort(-s)[:50]) if t in gold) / ng)
    out = {f"{t}|{K}": {"r": float(np.mean(d["r"])), "g": float(np.mean(d["g"])), "n": len(d["r"])} for (t, K), d in acc.items()}
    names = ["ensemble"] + [f"m{i}" for i in range(len(members))]
    for K in KS:
        print(f"K={K}: " + " | ".join(f"{n}={out[f'{n}|{K}']['r']:.3f}/{out[f'{n}|{K}']['g']:.3f}" for n in names if f"{n}|{K}" in out))
    print("mem points:", paths)
    json.dump(dict(members=paths, metrics=out), open(args.out, "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
