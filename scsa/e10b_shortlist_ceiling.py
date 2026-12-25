# -*- coding: utf-8 -*-
"""E10b: ceiling of candidate re-ranking when the re-ranker can only see the top-N path-cost candidates (N=10/20/30),
Star D=3 m=5, fill to K.  This is the ceiling of any verifier that works on a shortlist."""
import pickle, numpy as np
from collections import defaultdict
from assemble import fill, evaluate
from e10_headroom import recs, scores, star_candidates, paths_for, KS, cls

for N in (10, 20, 30):
    rec = {k: [] for k in KS}; hit = 0; per_cls = defaultdict(lambda: {k: [] for k in KS})
    for r in recs:
        s = scores[r["id"]]; ranked, reach, parents = star_candidates(r, s, 3); ans = set(r["answer_ids"])
        top = ranked[:N]; gold_c = [v for v in top if v in ans]
        if gold_c: hit += 1
        cands = gold_c + [v for v in top if v not in ans][: 5 - len(gold_c)]
        chosen = paths_for(cands, reach, parents)
        for k in KS:
            v = evaluate(r, fill(chosen, s, k), k)["recall"]; rec[k].append(v); per_cls[cls(r)][k].append(v)
    print(f"shortlist N={N:2d}: answer in shortlist {hit/len(recs):.3f} | " + " ".join(f"K={k}: {np.mean(rec[k]):.3f}" for k in KS) +
          " | by class: " + " ".join(f"{c}: " + "/".join(f"{np.mean(v[k]):.3f}" for k in KS) for c, v in sorted(per_cls.items())))
