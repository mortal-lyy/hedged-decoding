# -*- coding: utf-8 -*-
"""E10 headroom study for the next algorithm:
 (A) variant ceiling: per-question best of {topk, star, mix, ecd} at each K (final2_s42 selections)
 (B) candidate-identification ceiling: Star decoding with the true answer forced to the top of the candidate list
 (C) where the true answer ranks among path-cost candidates, and whether the no-evidence reader already knows it
"""
import pickle, json, numpy as np
from collections import defaultdict
from assemble import bounded_dijkstra, path_triples, fill, evaluate, EPS

P = r"D:\scsa_work\data\proc\test.pkl"; R = r"D:\scsa_work\runs"
recs = [r for r in pickle.load(open(P, "rb")) if r["gold_mask"].sum() > 0 and r["seed_ids"]]
byid = {r["id"]: r for r in recs}
scores = pickle.load(open(fr"{R}\scores_full_gte_test_s42.pkl", "rb"))
sel = pickle.load(open(fr"{R}\final2_s42_sel.pkl", "rb"))
KS = [25, 50, 100]


def cls(r):
    n = len(r["seed_ids"])
    return "1 seed" if n == 1 else ("2 seeds" if n == 2 else "3+ seeds")


# ---------------- (A) variant ceiling ----------------
print("== (A) variant ceiling (seed 42, GTSQA n=%d)" % len(recs))
for k in KS:
    per = {st: [] for st in ("topk", "star", "mix", "ecd")}; best = []; who = defaultdict(int)
    for r in recs:
        d = sel[r["id"]]; vals = {st: evaluate(r, d[(st, k)], k)["recall"] for st in per}
        for st, v in vals.items(): per[st].append(v)
        m = max(vals.values()); best.append(m); who[max(vals, key=vals.get)] += 1
    print(f"K={k:3d} " + " ".join(f"{st}={np.mean(v):.3f}" for st, v in per.items()) + f" | per-question best={np.mean(best):.3f} | argmax counts={dict(who)}")

# ---------------- (B)+(C) candidate analysis with Star ----------------
def star_candidates(r, s, D):
    h, t, n = r["h"], r["t"], len(r["ent_labels"]); seeds = r["seed_ids"]; seed_set = set(seeds)
    w = -np.log(s + EPS); adj = [[] for _ in range(n)]
    for i in range(len(h)):
        adj[h[i]].append((t[i], i, w[i])); adj[t[i]].append((h[i], i, w[i]))
    reach, parents = [], []
    for sd in seeds:
        oc, par = bounded_dijkstra(adj, sd, D, n); reach.append(oc); parents.append(par)
    cand = defaultdict(lambda: [0.0, 0])
    for oc in reach:
        for v, (c, d) in oc.items():
            if v not in seed_set:
                cand[v][0] += c; cand[v][1] += 1
    need = len(seeds)
    ranked = [v for v, _ in sorted(cand.items(), key=lambda kv: (-(kv[1][1] >= need), -kv[1][1], kv[1][0]))]
    return ranked, reach, parents


def paths_for(cands, reach, parents):
    chosen, seen = [], set()
    for v in cands:
        for oc, par in zip(reach, parents):
            if v in oc:
                for tid in path_triples(par, v, oc[v][1]):
                    if tid not in seen:
                        seen.add(tid); chosen.append(int(tid))
    return chosen


noev = json.load(open(fr"{R}\reader_noevidence.json", encoding="utf-8"))
noev_em = {int(k): str(v["em"]) == "True" for k, v in noev.items()}
for D, m in ((2, 3), (3, 5)):
    print(f"\n== (B)/(C) Star D={D}, m={m}")
    buckets = defaultdict(int); know = defaultdict(lambda: [0, 0]); rec_star = {k: [] for k in KS}; rec_forced = {k: [] for k in KS}
    rec_cls = defaultdict(lambda: {k: [[], []] for k in KS})
    for r in recs:
        s = scores[r["id"]]; ranked, reach, parents = star_candidates(r, s, D)
        ans = set(r["answer_ids"]); pos = [i for i, v in enumerate(ranked) if v in ans]
        rk = pos[0] + 1 if pos else None
        b = "unreachable" if rk is None else ("1" if rk == 1 else "2-3" if rk <= 3 else "4-5" if rk <= 5 else "6-10" if rk <= 10 else "11-20" if rk <= 20 else ">20")
        buckets[b] += 1
        if r["id"] in noev_em:
            know[b][0] += noev_em[r["id"]]; know[b][1] += 1
        base = paths_for(ranked[:m], reach, parents)
        gold_c = [v for v in ranked if v in ans][:m]
        forced = paths_for(gold_c + [v for v in ranked if v not in ans][: m - len(gold_c)], reach, parents)
        for k in KS:
            a = evaluate(r, fill(base, s, k), k)["recall"]; bb = evaluate(r, fill(forced, s, k), k)["recall"]
            rec_star[k].append(a); rec_forced[k].append(bb); rec_cls[cls(r)][k][0].append(a); rec_cls[cls(r)][k][1].append(bb)
    tot = sum(buckets.values())
    print("true-answer rank among path-cost candidates:", {b: f"{v} ({v/tot:.1%})" for b, v in sorted(buckets.items(), key=lambda kv: kv[0])})
    print("no-evidence reader already correct, by rank bucket:", {b: f"{c}/{n} ({c/max(n,1):.0%})" for b, (c, n) in know.items()})
    for k in KS:
        print(f"K={k:3d} star={np.mean(rec_star[k]):.3f} forced-answer ceiling={np.mean(rec_forced[k]):.3f} (+{np.mean(rec_forced[k])-np.mean(rec_star[k]):.3f})  by class: " +
              " ".join(f"{c}: {np.mean(v[k][0]):.3f}->{np.mean(v[k][1]):.3f}" for c, v in sorted(rec_cls.items())))
