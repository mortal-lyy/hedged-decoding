# -*- coding: utf-8 -*-
import sys
sys.path.insert(0, r"C:\Users\user\scsa")
import torch
import z13_ci as z

fe = z.feats_of("featsU_cwq_test_s42.pkl")
sc = z.scores_of("scores_cwq_test_s42.pkl")
it = z.build_items(fe, sc)
print("items", len(it), "first qid", next(iter(it)))
ck = z.ckpt("lhdL_cwq_s42.pt")
print("ck", len(ck["mu"]), len(ck["qmu"]))
bad = 0
for qid, (X, qf, M, U, g, ng, gs) in it.items():
    if X.shape[1] != len(ck["mu"]) or qf.shape[0] != len(ck["qmu"]):
        bad += 1
        if bad <= 3:
            print("bad", qid, X.shape, qf.shape)
print("bad count", bad)
c = z.eval_cell(it, sc, ck)
print("eval", type(c), None if c is None else len(c))
