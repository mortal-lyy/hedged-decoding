# -*- coding: utf-8 -*-
"""A12: zero-shot transfer of the GTSQA-trained weight network to CWQ.

The feature space is graph/score based only, so the CWQ hypotheses can be scored with the GTSQA normalizer and network.
Reports recall / gold-complete rate for the transferred selector, the CWQ-trained selector (if a checkpoint is given),
and Top-K.

python p6_transfer.py
"""
import argparse, json, pickle
from collections import defaultdict
import numpy as np
import torch
from assemble import fill
from lhd_train import LHD, include_mask

KS = (25, 50, 100)


def run(feats, scores, ckpt, tag, acc):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = LHD(len(ck["mu"]), len(ck["qmu"]), ck["hid"], ck["use_temp"], ck.get("structured", False))
    model.load_state_dict(ck["state"]); model.eval()
    mu, sd, qmu, qsd = [torch.from_numpy(ck[k]) for k in ("mu", "sd", "qmu", "qsd")]
    eps = ck.get("eps", 0.01); d = len(ck["mu"])
    n = 0
    with torch.no_grad():
        for qid, q in feats.items():
            if qid not in scores or not q["hyps"]: continue
            X = np.stack([h["feats"] for h in q["hyps"]])
            if X.shape[1] != d:
                X = X[:, :d]
            X = torch.from_numpy(X); qf = torch.from_numpy(q["qfeats"][: len(qmu)])
            w, _, _ = model((X - mu) / sd, (qf - qmu) / qsd, X)
            m = include_mask(w, eps).numpy(); wn = w.numpy() * m
            wn = wn / wn.sum() if wn.sum() > 0 else w.numpy()
            g = defaultdict(float)
            for hi, h in enumerate(q["hyps"]):
                for t in h["tids"]: g[t] += wn[hi] / len(h["tids"])
            order = [int(t) for t, _ in sorted(g.items(), key=lambda kv: -kv[1])]
            s = scores[qid]; gold = set(q["gold"])
            for K in KS:
                T = fill(order, s, K); Ts = set(T); hit = sum(1 for t in gold if t in Ts)
                r = hit / len(gold) if gold else np.nan
                acc[(tag, K)]["recall"].append(r)
                acc[(tag, K)]["gold_full"].append(float(all(t in Ts for t in gold)) if gold else np.nan)
                Tk = [int(i) for i in np.argsort(-s)[:K]]; Tks = set(Tk); hitk = sum(1 for t in gold if t in Tks)
                acc[("topk", K)]["recall"].append(hitk / len(gold) if gold else np.nan)
                acc[("topk", K)]["gold_full"].append(float(all(t in Tks for t in gold)) if gold else np.nan)
            n += 1
    print(tag, "questions", n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default=r"D:\scsa_work\runs\lhd\featsU_cwq_test_s42.pkl")
    ap.add_argument("--scores", default=r"D:\scsa_work\runs\scores_cwq_test_s42.pkl")
    ap.add_argument("--ckpt-src", default=r"D:\scsa_work\runs\lhd\lhdU_s42.pt")
    ap.add_argument("--ckpt-tgt", default=r"D:\scsa_work\runs\lhd\lhdU_cwq_s42.pt")
    ap.add_argument("--out", default=r"D:\scsa_work\runs\ext\p6_transfer_s42.json")
    args = ap.parse_args()
    feats = pickle.load(open(args.feats, "rb")); scores = pickle.load(open(args.scores, "rb"))
    acc = defaultdict(lambda: defaultdict(list))
    run(feats, scores, args.ckpt_src, "gtsqa->cwq", acc)
    try:
        run(feats, scores, args.ckpt_tgt, "cwq-trained", acc)
    except Exception as e:
        print("target ckpt skipped:", e)
    out = {f"{t}|{K}": {m: float(np.nanmean(v)) for m, v in d.items()} | {"n": len(d["recall"])} for (t, K), d in acc.items()}
    json.dump(out, open(args.out, "w"), indent=1)
    for K in KS:
        print(f"K={K:3d}: " + " | ".join(f"{t}: rec={out[f'{t}|{K}']['recall']:.3f} gold={out[f'{t}|{K}']['gold_full']:.3f}"
                                        for t in ("gtsqa->cwq", "cwq-trained", "topk") if f"{t}|{K}" in out))


if __name__ == "__main__":
    main()
