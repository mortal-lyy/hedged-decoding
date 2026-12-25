# -*- coding: utf-8 -*-
import pickle
import numpy as np
import torch
from lhd_train import LHD, include_mask

L = r"D:\scsa_work\runs\lhd"
R = r"D:\scsa_work\runs"
fe = pickle.load(open(fr"{L}\featsU_cwq_test_s42.pkl", "rb"))
sc = pickle.load(open(fr"{R}\scores_cwq_test_s42.pkl", "rb"))
ck = torch.load(fr"{L}\lhdL_cwq_s42.pt", map_location="cpu", weights_only=False)
print("dims ck", len(ck["mu"]), len(ck["qmu"]))
n = 0
for qid, q in fe.items():
    if qid not in sc: continue
    hy = q.get("hyps") or []
    gold = q.get("gold") or []
    print("qid", qid, "type", type(qid), "nhyp", len(hy), "ngold", len(gold),
          "score type", type(sc[qid]), "len score", len(sc[qid]))
    if hy:
        h = hy[0]
        print(" hyp feats type", type(h["feats"]), np.asarray(h["feats"]).shape,
              "qfeats", np.asarray(q["qfeats"]).shape, "tids", len(h["tids"]))
    n += 1
    if n >= 3: break
