# -*- coding: utf-8 -*-
"""E10f: why are 12% of test answers outside the top-100 path-cost pool, and can a union pool fix it?
Diagnoses the missed answers (coverage by seeds, rank) and measures coverage of union pools that add
(a) a per-coverage-level quota and (b) question-candidate text similarity (gte embeddings, cached)."""
import numpy as np, pickle
from collections import defaultdict
from assemble import bounded_dijkstra, EPS
from retriever import EmbCache

P = r"D:\scsa_work\data\proc\test.pkl"; R = r"D:\scsa_work\runs"
recs = [r for r in pickle.load(open(P, "rb")) if r["gold_mask"].sum() > 0 and r["seed_ids"]]
scores = pickle.load(open(fr"{R}\scores_full_gte_test_s42.pkl", "rb"))
cache = EmbCache(r"D:\scsa_work\data\emb_gte")
NS = (50, 100, 150, 200)

miss = defaultdict(int); cov_stats = []; rank_stats = []; n_full = []
pools = defaultdict(lambda: defaultdict(list)); split_pools = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
for r in recs:
    s = scores[r["id"]]; ans = set(r["answer_ids"]); tt = [x for x in r["test_type"] if x != "ALL"]
    h, t, n = r["h"], r["t"], len(r["ent_labels"]); seeds = r["seed_ids"]; seed_set = set(seeds)
    w = -np.log(s + EPS); adj = [[] for _ in range(n)]
    for i in range(len(h)):
        adj[h[i]].append((t[i], i, w[i])); adj[t[i]].append((h[i], i, w[i]))
    reach = [bounded_dijkstra(adj, sd, 3, n)[0] for sd in seeds]
    cand = defaultdict(lambda: [0.0, 0])
    for oc in reach:
        for v, (c, d) in oc.items():
            if v not in seed_set:
                cand[v][0] += c; cand[v][1] += 1
    need = len(seeds)
    cur = sorted(cand, key=lambda v: (-(cand[v][1] >= need), -cand[v][1], cand[v][0]))
    # diagnosis of answers outside the current top-100
    pos = [i for i, v in enumerate(cur) if v in ans]
    if pos and pos[0] >= 100:
        a = cur[pos[0]]; cov_stats.append(cand[a][1] / need); rank_stats.append(pos[0] + 1)
        n_full.append(sum(1 for v in cand if cand[v][1] >= need))
        miss["cov<need" if cand[a][1] < need else "cov=need"] += 1
    # similarity ordering among reachable candidates
    q = cache.question(r["question"]).numpy()[0]
    ids = list(cand.keys()); emb = cache.lookup([r["ent_labels"][v] for v in ids]).numpy()
    sim = emb @ q; by_sim = [ids[i] for i in np.argsort(-sim)]
    # per-coverage-level quota ordering: round-robin over coverage levels, each level by summed cost
    levels = defaultdict(list)
    for v in cur: levels[cand[v][1]].append(v)
    rr, lv = [], sorted(levels, reverse=True); ptr = {k: 0 for k in lv}
    while len(rr) < len(cur):
        for k in lv:
            if ptr[k] < len(levels[k]): rr.append(levels[k][ptr[k]]); ptr[k] += 1
    def union(a, b, na, nb):
        out, seen = [], set()
        for v in a[:na] + b[:nb]:
            if v not in seen: seen.add(v); out.append(v)
        return out
    orders = {"current": lambda N: cur[:N], "similarity only": lambda N: by_sim[:N], "coverage round-robin": lambda N: rr[:N],
              "current 70% + sim 30%": lambda N: union(cur, by_sim, int(N * 0.7), N - int(N * 0.7)),
              "current 50% + sim 50%": lambda N: union(cur, by_sim, N // 2, N - N // 2),
              "current 50% + round-robin 50%": lambda N: union(cur, rr, N // 2, N - N // 2),
              "cur 40% + sim 30% + rr 30%": lambda N: union(union(cur, by_sim, int(N * 0.4), int(N * 0.3)), rr, N, int(N * 0.3))}
    for name, f in orders.items():
        for N in NS:
            hit = any(v in ans for v in f(N)); pools[name][N].append(hit)
            for x in tt: split_pools[name][x][N].append(hit)

print(f"answers outside current top-100: {len(rank_stats)} / {len(recs)}; {dict(miss)}")
if rank_stats:
    print(f"  their rank: median {np.median(rank_stats):.0f}, p90 {np.percentile(rank_stats, 90):.0f}; seed-coverage ratio mean {np.mean(cov_stats):.2f}; fully-covered candidates per question median {np.median(n_full):.0f}")
for name, d in pools.items():
    print(f"{name:32s} " + " ".join(f"N={N}:{np.mean(d[N]):.3f}" for N in NS) + "  | N=100 by split: " +
          " ".join(f"{x[:12]}={np.mean(v[100]):.3f}" for x, v in sorted(split_pools[name].items())))
