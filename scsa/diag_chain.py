# -*- coding: utf-8 -*-
import pickle
import numpy as np

recs = pickle.load(open(r"D:\scsa_work\data\proc\test_sub400.pkl", "rb"))[:20]
sels = pickle.load(open(r"D:\scsa_work\runs\lhd\sel_lhdLretr_s42.pkl", "rb"))
shown = 0
for r in recs:
    gold = set(int(a) for a in r["answer_ids"])
    sel = sels[r["id"]][("lhd", 50)]
    if any(int(r["h"][i]) in gold or int(r["t"][i]) in gold for i in sel):
        continue
    gm = [int(t) for t in np.where(r["gold_mask"])[0]]
    print("qid", r["id"], "type", r["test_type"])
    print("Q:", r["question"])
    print("seeds:", [r["ent_labels"][int(s)] for s in r["seed_ids"]])
    print("answers:", [r["ent_labels"][a] for a in sorted(gold)], "| answers_text:", r.get("answers_text"))
    for g in gm[:6]:
        print("  gold:", r["ent_labels"][int(r["h"][g])], "--", r["rel_labels"][int(r["r"][g])], "-->",
              r["ent_labels"][int(r["t"][g])], "| h=", int(r["h"][g]), "t=", int(r["t"][g]))
    print()
    shown += 1
    if shown == 2:
        break
