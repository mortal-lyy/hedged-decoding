# -*- coding: utf-8 -*-
"""Official SubgraphRAG retrieval_result.pth -> our selection file + score file.

retrieval_result[id]['scored_triples'] = [(h, r, t, score)] (top max_K, descending). Triples are mapped back to the
indices of our candidate-graph records (same parquet rows, same order) by their (h, r, t) strings.
Writes sel[qid][('sgrO', K)] and, with --scores-out, a dense score vector per question (unlisted triples get -1) so
the official scorer can also be plugged into our selection (hedged decoding on top of the official scores).

python adapt_result.py --result .../retrieval_result.pth --pkl $P/cwq_test.pkl --out $R/sel_sgrO_cwq_s42.pkl --ks 25 50 100
"""
import argparse, pickle
import numpy as np, torch

ap = argparse.ArgumentParser()
ap.add_argument("--result", required=True); ap.add_argument("--pkl", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--ks", nargs="+", type=int, default=[25, 50, 100]); ap.add_argument("--scores-out", default=None)
a = ap.parse_args()
res = torch.load(a.result, map_location="cpu", weights_only=False)
recs = pickle.load(open(a.pkl, "rb"))
sel, scores = {}, {}; n_missing = n_unmapped = n_trip = 0
for rec in recs:
    key = rec.get("qid_str", rec["id"])
    if key not in res:
        n_missing += 1; continue
    E, Rl = rec["ent_labels"], rec["rel_labels"]
    index = {}
    for i in range(len(rec["h"])):
        index.setdefault((E[rec["h"][i]], Rl[rec["r"][i]], E[rec["t"][i]]), []).append(i)
    order = []; sc = np.full(len(rec["h"]), -1.0, dtype=np.float32); seen = set()
    for (h, r, t, s) in res[key]["scored_triples"]:
        n_trip += 1
        ids = index.get((h, r, t))
        if ids is None:
            n_unmapped += 1; continue
        for i in ids:
            if i not in seen:
                seen.add(i); order.append(i); sc[i] = s
    sel[rec["id"]] = {("sgrO", K): order[:K] for K in a.ks}; scores[rec["id"]] = sc
pickle.dump(sel, open(a.out, "wb"), protocol=4)
if a.scores_out: pickle.dump(scores, open(a.scores_out, "wb"), protocol=4)
print(f"records {len(recs)} mapped {len(sel)} missing-in-result {n_missing} scored triples {n_trip} unmapped {n_unmapped}")
print("saved", a.out)
