# -*- coding: utf-8 -*-
"""Build a plain top-k selection pkl from base scores (for reader comparisons at a new budget)."""
import pickle, sys
import numpy as np

pkl, scores_p, out, K = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
scores = pickle.load(open(scores_p, "rb"))
sel = {}
for qid, s in scores.items():
    order = [int(i) for i in np.argsort(-np.asarray(s))]
    sel[qid] = {("topk", K): order[:K]}
pickle.dump(sel, open(out, "wb"), protocol=4)
print(f"{out}: {len(sel)} questions, K={K}")
