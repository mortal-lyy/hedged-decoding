# -*- coding: utf-8 -*-
"""Compare selections per question with paired bootstrap: e.g. learned weights + ranker posterior (lhdR) vs hybrid (fixed weights + ranker
posterior), vs LHD path-cost, vs VHD, vs Star.  python compare_sels.py --pkl test.pkl --a name=sel.pkl:strategy ... --seed 42"""
import argparse, pickle, numpy as np
from collections import defaultdict
from assemble import evaluate
from lhd_train import cls

ap = argparse.ArgumentParser(); ap.add_argument("--pkl", required=True); ap.add_argument("--sels", nargs="+", required=True); ap.add_argument("--ks", nargs="+", type=int, default=[25, 50, 100])
args = ap.parse_args()
recs = {r["id"]: r for r in pickle.load(open(args.pkl, "rb")) if r["gold_mask"].sum() > 0 and r["seed_ids"]}
S = {}
for x in args.sels:
    name, rest = x.split("=", 1); path, strat = rest.rsplit(":", 1)
    d = pickle.load(open(path, "rb")); S[name] = {q: {K: d[q][(strat, K)] for K in args.ks if (strat, K) in d[q]} for q in d if q in recs}
names = list(S); ids = [q for q in recs if all(q in S[n] for n in names)]
per = {n: {K: np.array([evaluate(recs[q], S[n][q][K], K)["recall"] for q in ids]) for K in args.ks} for n in names}
rng = np.random.default_rng(0)
print(f"n={len(ids)}  " + "  ".join(f"{n}: " + "/".join(f"{per[n][K].mean():.3f}" for K in args.ks) for n in names))
base = names[0]
for n in names[1:]:
    out = []
    for K in args.ks:
        d = per[base][K] - per[n][K]; bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
        out.append(f"K={K} {d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f},{np.percentile(bs, 97.5):+.3f}]")
    print(f"{base} - {n}: " + "  ".join(out))
for tt in ("in_distribution", "unseen_relation_type", "unseen_graph_type"):
    sub = [i for i, q in enumerate(ids) if tt in recs[q]["test_type"]]
    print(f"  {tt:20s} n={len(sub):4d} " + "  ".join(f"{n}: " + "/".join(f"{per[n][K][sub].mean():.3f}" for K in args.ks) for n in names))
byc = defaultdict(list)
for i, q in enumerate(ids): byc[cls(recs[q])].append(i)
for c in sorted(byc):
    print(f"  class {c:16s} n={len(byc[c]):4d} " + "  ".join(f"{n}@50={per[n][50][byc[c]].mean():.3f}" for n in names))
