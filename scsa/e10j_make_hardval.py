# -*- coding: utf-8 -*-
"""Assemble the hard-validation subset (ids from e10i) into one pkl + one scores file for the pilots/tuning."""
import pickle, json
ids = set(json.load(open(r"D:\scsa_work\data\proc\hardval_ids.json")))
src = {r"D:\scsa_work\data\proc\val.pkl": r"D:\scsa_work\runs\scores_full_gte_val_s42.pkl",
       r"D:\scsa_work\data\proc\rr_train.pkl": r"D:\scsa_work\runs\scores_full_gte_rr_s42.pkl",
       r"D:\scsa_work\data\proc\rr_extra.pkl": r"D:\scsa_work\runs\scores_full_gte_rrx_s42.pkl"}
recs, scores = [], {}
for p, sp in src.items():
    rs = [r for r in pickle.load(open(p, "rb")) if r["id"] in ids]; sc = pickle.load(open(sp, "rb"))
    for r in rs:
        if r["id"] in sc: recs.append(r); scores[r["id"]] = sc[r["id"]]
    print(p, len(rs))
pickle.dump(recs, open(r"D:\scsa_work\data\proc\hardval.pkl", "wb"), protocol=4)
pickle.dump(scores, open(r"D:\scsa_work\runs\scores_hardval_s42.pkl", "wb"), protocol=4)
print("hardval records", len(recs), "with scores", len(scores))
