# -*- coding: utf-8 -*-
"""E10e: candidate-pool coverage on the TEST set under different pool orderings and sizes (CPU only).
Why: with the current ordering (seeds-covered desc, summed cost asc) the top-100 pool holds the answer for only 88% of
test questions (99% on validation).  The verifier can only pick what is in the pool, so the ordering matters."""
import numpy as np, pickle
from collections import defaultdict
from assemble import bounded_dijkstra, EPS

P = r"D:\scsa_work\data\proc\test.pkl"; R = r"D:\scsa_work\runs"
recs = [r for r in pickle.load(open(P, "rb")) if r["gold_mask"].sum() > 0 and r["seed_ids"]]
scores = pickle.load(open(fr"{R}\scores_full_gte_test_s42.pkl", "rb"))
NS = (50, 100, 150, 200, 300)


def reach_all(r, s, D):
    h, t, n = r["h"], r["t"], len(r["ent_labels"]); seeds = r["seed_ids"]
    w = -np.log(s + EPS); adj = [[] for _ in range(n)]
    for i in range(len(h)):
        adj[h[i]].append((t[i], i, w[i])); adj[t[i]].append((h[i], i, w[i]))
    return [bounded_dijkstra(adj, sd, D, n)[0] for sd in seeds], set(seeds)


hits = defaultdict(lambda: defaultdict(list)); split_hits = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
for r in recs:
    s = scores[r["id"]]; ans = set(r["answer_ids"]); tt = [x for x in r["test_type"] if x != "ALL"]
    for D in (3, 4):
        reach, seed_set = reach_all(r, s, D)
        cand = defaultdict(lambda: {"sum": 0.0, "cov": 0, "min": float("inf"), "hops": 0})
        for oc in reach:
            for v, (c, d) in oc.items():
                if v in seed_set: continue
                e = cand[v]; e["sum"] += c; e["cov"] += 1; e["min"] = min(e["min"], c); e["hops"] += d
        need = len(reach)
        orders = {
            "cov_then_sum (current)": sorted(cand, key=lambda v: (-(cand[v]["cov"] >= need), -cand[v]["cov"], cand[v]["sum"])),
            "sum_only": sorted(cand, key=lambda v: cand[v]["sum"]),
            "cov_then_mean": sorted(cand, key=lambda v: (-cand[v]["cov"], cand[v]["sum"] / cand[v]["cov"])),
            "mean_cost_only": sorted(cand, key=lambda v: cand[v]["sum"] / cand[v]["cov"]),
            "per_hop_cost": sorted(cand, key=lambda v: cand[v]["sum"] / max(cand[v]["hops"], 1)),
        }
        # union pool: interleave two orderings
        a, b = orders["cov_then_sum (current)"], orders["per_hop_cost"]; seen = set(); inter = []
        for x, y in zip(a + [None] * len(b), b + [None] * len(a)):
            for v in (x, y):
                if v is not None and v not in seen: seen.add(v); inter.append(v)
        orders["interleave(current, per_hop)"] = inter
        for name, lst in orders.items():
            for N in NS:
                hit = any(v in ans for v in lst[:N]); hits[(D, name)][N].append(hit)
                for x in tt: split_hits[(D, name)][x][N].append(hit)
        hits[(D, "reachable at all")][0].append(any(v in ans for v in cand))

for (D, name), d in sorted(hits.items()):
    if name == "reachable at all":
        print(f"D={D} reachable at all: {np.mean(d[0]):.3f}"); continue
    print(f"D={D} {name:30s} " + " ".join(f"N={N}:{np.mean(d[N]):.3f}" for N in NS))
print("\nper split, D=3, N=100:")
for (D, name), sp in sorted(split_hits.items()):
    if D != 3: continue
    print(f"  {name:30s} " + " ".join(f"{x[:12]}={np.mean(v[100]):.3f}" for x, v in sorted(sp.items())))
