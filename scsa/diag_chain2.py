# -*- coding: utf-8 -*-
import pickle
import numpy as np

recs = {r["id"]: r for r in pickle.load(open(r"D:\scsa_work\data\proc\test_sub400.pkl", "rb"))}
sels = pickle.load(open(r"D:\scsa_work\runs\lhd\sel_lhdLretr_s42.pkl", "rb"))
r = recs[102]
gold = [int(a) for a in r["answer_ids"]]
print("answer_ids:", gold, [r["ent_labels"][a] for a in gold])
print("399 label:", r["ent_labels"][399], "| 399 in gold:", 399 in gold)
gm = [int(t) for t in np.where(r["gold_mask"])[0]]
sel = [int(i) for i in sels[102][("lhd", 50)]]
print("gold mask triples:", gm)
print("in sel:", [g in sel for g in gm])
g = 304 if 304 in gm else gm[-1]
print("gold triple", g, "h=", int(r["h"][g]), "t=", int(r["t"][g]), "in sel:", g in sel)
print("h/t of that triple:", r["ent_labels"][int(r["h"][g])], "|", r["ent_labels"][int(r["t"][g])])
print("answer id 399 == t?", int(r["t"][g]) == gold[0])
print("n triples:", len(r["h"]), "nt ent labels:", len(r["ent_labels"]))
