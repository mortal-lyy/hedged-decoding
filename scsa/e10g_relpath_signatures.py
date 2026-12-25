# -*- coding: utf-8 -*-
"""E10g: relation-path signatures as a screening level.  For every candidate, its signature is the tuple over seeds of the
relation sequence (with direction) along its cheapest path.  Questions: how many signatures exist, where does the true
answer's signature rank (by min summed cost), and how large is the entity pool after keeping the top-S signatures?"""
import numpy as np, pickle
from collections import defaultdict
from assemble import bounded_dijkstra, path_triples, EPS

P = r"D:\scsa_work\data\proc\test.pkl"; R = r"D:\scsa_work\runs"
recs = [r for r in pickle.load(open(P, "rb")) if r["gold_mask"].sum() > 0 and r["seed_ids"]]
scores = pickle.load(open(fr"{R}\scores_full_gte_test_s42.pkl", "rb"))

n_sig, sig_rank, missed_sig_rank, pool_hits = [], [], [], defaultdict(list); split_hits = defaultdict(lambda: defaultdict(list)); sizes = defaultdict(list)
for r in recs:
    s = scores[r["id"]]; ans = set(r["answer_ids"]); tt = [x for x in r["test_type"] if x != "ALL"]
    h, t, rel, n = r["h"], r["t"], r["r"], len(r["ent_labels"]); seeds = r["seed_ids"]; seed_set = set(seeds)
    w = -np.log(s + EPS); adj = [[] for _ in range(n)]
    for i in range(len(h)):
        adj[h[i]].append((t[i], i, w[i])); adj[t[i]].append((h[i], i, w[i]))
    reach, parents = [], []
    for sd in seeds:
        oc, par = bounded_dijkstra(adj, sd, 3, n); reach.append(oc); parents.append(par)
    need = len(seeds)
    cand = {}
    for v in set().union(*[set(oc) for oc in reach]):
        if v in seed_set: continue
        if not all(v in oc for oc in reach): continue  # fully covered only (all missed answers are fully covered)
        sig = []
        for oc, par in zip(reach, parents):
            tids = path_triples(par, v, oc[v][1])[::-1]
            seq = []
            node = None
            for i in tids:
                # direction relative to walking from the seed
                seq.append((int(rel[i]), "f" if (node is None and h[i] in seed_set) or (node is not None and h[i] == node) else "b"))
                node = t[i] if (node is None and h[i] in seed_set) or (node is not None and h[i] == node) else h[i]
            sig.append(tuple(seq))
        cand[v] = (tuple(sig), sum(oc[v][0] for oc in reach))
    groups = defaultdict(list)
    for v, (sig, c) in cand.items(): groups[sig].append((c, v))
    order = sorted(groups, key=lambda g: min(c for c, _ in groups[g]))
    n_sig.append(len(order))
    gold = [v for v in cand if v in ans]
    if not gold:
        sig_rank.append(None)
    else:
        rk = min(order.index(cand[v][0]) for v in gold) + 1; sig_rank.append(rk)
        cur = sorted(cand, key=lambda v: cand[v][1]); pos = min(cur.index(v) for v in gold)
        if pos >= 100: missed_sig_rank.append(rk)
    # pool from the top-S signatures with a per-signature entity quota, capped at 100 entities
    for S in (10, 20, 30, 50):
        pool = []
        for g in order[:S]:
            pool += [v for _, v in sorted(groups[g])[: max(1, 100 // S)]]
        pool = pool[:100]
        hit = any(v in ans for v in pool); pool_hits[S].append(hit); sizes[S].append(len(pool))
        for x in tt: split_hits[S][x].append(hit)

sr = [x for x in sig_rank if x]
print(f"questions {len(recs)}; distinct signatures per question: median {np.median(n_sig):.0f}, p90 {np.percentile(n_sig, 90):.0f}")
print("gold signature rank (all questions): " + " ".join(f"<={k}: {np.mean([x <= k for x in sr]):.3f}" for k in (1, 3, 5, 10, 20, 50)))
print("gold signature rank (answers outside entity top-100): " + " ".join(f"<={k}: {np.mean([x <= k for x in missed_sig_rank]):.3f}" for k in (1, 3, 5, 10, 20, 50)) + f"  n={len(missed_sig_rank)}")
for S in (10, 20, 30, 50):
    print(f"pool = top-{S} signatures x {max(1, 100 // S)} entities (<=100): coverage {np.mean(pool_hits[S]):.3f}, size median {np.median(sizes[S]):.0f} | " +
          " ".join(f"{x[:12]}={np.mean(v):.3f}" for x, v in sorted(split_hits[S].items())))
