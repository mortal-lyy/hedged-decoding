# -*- coding: utf-8 -*-
"""Agreement between two selection files (e.g. official PCST solver vs the networkx substitute).
python compare_sel.py A.pkl stratA B.pkl stratB K
"""
import pickle, sys
import numpy as np

a_p, a_s, b_p, b_s, K = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
A = pickle.load(open(a_p, "rb")); B = pickle.load(open(b_p, "rb"))
jac, same, na, nb = [], 0, [], []
ids = sorted(set(A) & set(B))
for q in ids:
    x = set(A[q].get((a_s, K), [])); y = set(B[q].get((b_s, K), []))
    u = len(x | y); jac.append(len(x & y) / u if u else 1.0); same += x == y; na.append(len(x)); nb.append(len(y))
print(f"questions {len(ids)}  mean Jaccard {np.mean(jac):.3f}  identical {same / max(1, len(ids)):.3f}  "
      f"mean size A {np.mean(na):.1f} B {np.mean(nb):.1f}")
