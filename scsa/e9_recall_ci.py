# -*- coding: utf-8 -*-
"""Paired-bootstrap CIs of recall@K for star/ecd/mix vs topk and ecd vs star on GTSQA (seed-42 strong-scorer selections)."""
import pickle, json, numpy as np
from assemble import evaluate
P = r"D:\scsa_work\data\proc\test.pkl"; S = r"D:\scsa_work\runs\final2_s42_sel.pkl"
recs = {r["id"]: r for r in pickle.load(open(P, "rb"))}; sel = pickle.load(open(S, "rb"))
rng = np.random.default_rng(0)
out = {}
for k in (25, 50, 100):
    rec = {}
    for st in ("topk", "star", "mix", "ecd"):
        rec[st] = {}
        for qid, d in sel.items():
            r = recs[qid]
            if r["gold_mask"].sum() == 0 or (st, k) not in d:
                continue
            rec[st][qid] = evaluate(r, d[(st, k)], k)["recall"]
    ids = sorted(set.intersection(*(set(v) for v in rec.values())))
    for a, b in (("star", "topk"), ("mix", "topk"), ("ecd", "topk"), ("ecd", "star"), ("star", "mix")):
        d = np.array([rec[a][i] - rec[b][i] for i in ids]); n = len(d)
        boots = np.array([d[rng.integers(0, n, n)].mean() for _ in range(2000)])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[f"{k}|{a}-{b}"] = {"d": float(d.mean()), "lo": float(lo), "hi": float(hi), "n": n}
        print(f"K={k:3d} {a:5s}-{b:5s} n={n} d={d.mean():+.4f} CI[{lo:+.4f},{hi:+.4f}]")
json.dump(out, open(r"D:\scsa_work\runs\e9_recall_ci_s42.json", "w"), indent=1)
