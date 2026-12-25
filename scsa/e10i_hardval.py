# -*- coding: utf-8 -*-
"""E10i: build a 'hard validation' subset from held-out training-distribution questions (val.pkl + rr_train.pkl + rr_extra.pkl):
the questions whose structure class (graph_isomorphism) is rarest in the scorer's training shards, plus deepest n_hops.
Writes the ids to D:\\scsa_work\\data\\proc\\hardval_ids.json and reports the field statistics."""
import pickle, json, glob, numpy as np
from collections import Counter

def load_fields(path):
    out = []
    for r in pickle.load(open(path, "rb")):
        if r["gold_mask"].sum() > 0 and r["seed_ids"]:
            out.append((r["id"], str(r.get("graph_isomorphism")), int(r.get("n_hops", 0)), len(r["seed_ids"]), path))
    return out

held = []
for p in (r"D:\scsa_work\data\proc\val.pkl", r"D:\scsa_work\data\proc\rr_train.pkl", r"D:\scsa_work\data\proc\rr_extra.pkl"):
    try:
        held += load_fields(p); print("loaded", p, len(held))
    except Exception as e:
        print("skip", p, e)
train_cnt = Counter()
for p in sorted(glob.glob(r"D:\scsa_work\data\proc\shards\train_s*.pkl")):
    for r in pickle.load(open(p, "rb")):
        train_cnt[str(r.get("graph_isomorphism"))] += 1
    print("counted", p, flush=True)
test = load_fields(r"D:\scsa_work\data\proc\test.pkl")
print("distinct structure classes: train", len(train_cnt), "held-out", len({x[1] for x in held}), "test", len({x[1] for x in test}))
print("held-out classes unseen in train:", sum(1 for x in held if train_cnt[x[1]] == 0), "/", len(held))
print("test classes unseen in train:", sum(1 for x in test if train_cnt[x[1]] == 0), "/", len(test))
# hard subset: rarest class first, then deeper, then more seeds
held.sort(key=lambda x: (train_cnt[x[1]], -x[2], -x[3]))
hard = held[:400]
print("hard subset: n=%d, class train-frequency median %.0f, n_hops mean %.2f, seeds mean %.2f" % (len(hard), np.median([train_cnt[x[1]] for x in hard]), np.mean([x[2] for x in hard]), np.mean([x[3] for x in hard])))
print("all held-out: n_hops mean %.2f, seeds mean %.2f; test: n_hops mean %.2f, seeds mean %.2f" % (np.mean([x[2] for x in held]), np.mean([x[3] for x in held]), np.mean([x[2] for x in test]), np.mean([x[3] for x in test])))
json.dump([x[0] for x in hard], open(r"D:\scsa_work\data\proc\hardval_ids.json", "w"))
json.dump({x[0]: x[4] for x in hard}, open(r"D:\scsa_work\data\proc\hardval_sources.json", "w"))
print("written hardval_ids.json")
