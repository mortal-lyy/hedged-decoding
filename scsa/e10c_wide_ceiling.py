# -*- coding: utf-8 -*-
"""E10c: wider shortlist ceilings (N=50/100/200/all) and the single-answer version of the forced ceiling, Star D=3, m=5."""
import numpy as np
from collections import defaultdict
from assemble import fill, evaluate
from e10_headroom import recs, scores, star_candidates, paths_for, KS, cls

multi = sum(1 for r in recs if len(r["answer_ids"]) > 1)
print(f"questions with >1 answer entity: {multi}/{len(recs)}")
for N in (50, 100, 200, 10**9):
    for one in (False, True):
        rec = {k: [] for k in KS}; hit = 0
        for r in recs:
            s = scores[r["id"]]; ranked, reach, parents = star_candidates(r, s, 3); ans = set(r["answer_ids"])
            top = ranked[:N]; gold_c = [v for v in top if v in ans]
            if one: gold_c = gold_c[:1]
            if gold_c: hit += 1
            cands = gold_c + [v for v in top if v not in ans][: 5 - len(gold_c)]
            chosen = paths_for(cands, reach, parents)
            for k in KS:
                rec[k].append(evaluate(r, fill(chosen, s, k), k)["recall"])
        print(f"N={'all' if N > 10**6 else N:>4} {'one gold' if one else 'all gold'}: answer in pool {hit/len(recs):.3f} | " + " ".join(f"K={k}: {np.mean(rec[k]):.3f}" for k in KS))
