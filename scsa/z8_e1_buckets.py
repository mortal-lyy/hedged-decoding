# -*- coding: utf-8 -*-
"""V2.1b: structure/answer-hedging gains bucketed by scorer quality (GNN gold-answer rank).

Reads the per-question dump from e1_2x2.py --dump-perq and reports, at [fill] K=50, the paired gain of
k5m5 / k5m1 / k1m5 over k1m1 for both scorer rows, split by the GNN rank of the best gold answer node.
"""
import argparse, json
from collections import defaultdict
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perq", required=True)
    ap.add_argument("--out", default=r"D:\scsa_work\runs\ext\z8_e1_buckets.json")
    args = ap.parse_args()
    d = json.load(open(args.perq))
    edges = [5, 20, 100, float("inf")]

    def bucket(r):
        if r is None: return "absent"
        for b in edges:
            if r < b: return f"rank<{int(b)}" if b != float("inf") else "rank>=100"
        return "absent"

    acc = defaultdict(lambda: defaultdict(list))
    nq = 0
    for qid, row in d.items():
        K = 50; var = "fill"
        gr = row.get("gold_rank")
        b = bucket(gr)
        for sc in ("gnn", "triple"):
            base = row.get(f"{sc}|1|1|{var}|{K}")
            if base is None: continue
            for km in ((5, 5), (5, 1), (1, 5)):
                v = row.get(f"{sc}|{km[0]}|{km[1]}|{var}|{K}")
                if v is None: continue
                acc[(sc, b)][f"k{km[0]}m{km[1]}"].append(v - base)
            acc[(sc, b)]["k1m1"].append(base)
        nq += 1
    out = {}
    print(f"n={nq}  rows: mean gain vs k1m1 at [fill] K=50, bucketed by GNN gold rank")
    for sc in ("gnn", "triple"):
        print(f"== {sc}")
        for b in ["rank<5", "rank<20", "rank<100", "rank>=100", "absent"]:
            if (sc, b) not in acc: continue
            v = acc[(sc, b)]
            out[f"{sc}|{b}"] = {k: dict(mean=float(np.mean(x)), n=len(x)) for k, x in v.items()}
            print(f"  {b:10s} n={len(v['k1m1']):3d} base={np.mean(v['k1m1']):.3f} "
                  + " ".join(f"{k}={np.mean(x):+.3f}" for k, x in v.items() if k != "k1m1"))
    json.dump(out, open(args.out, "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
