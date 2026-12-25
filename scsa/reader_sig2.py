import json, sys
import numpy as np
R = r"D:\scsa_work\runs"


def load(n):
    return {int(k): v for k, v in json.load(open(f"{R}\\{n}", encoding="utf-8")).items()}


rng = np.random.default_rng(0)


def comp(a, b, label):
    A, B = load(a), load(b); ids = sorted(set(A) & set(B))
    for tt in ["ALL", "in_distribution", "unseen_relation_type", "unseen_graph_type"]:
        sub = [i for i in ids if tt == "ALL" or tt in A[i]["test_type"]]
        if not sub:
            continue
        d = np.array([float(A[i]["em"]) - float(B[i]["em"]) for i in sub]); n = len(d)
        boots = np.array([d[rng.integers(0, n, n)].mean() for _ in range(2000)])
        lo, hi = np.percentile(boots, [2.5, 97.5]); p = (boots <= 0).mean() if d.mean() > 0 else (boots >= 0).mean()
        ma = np.mean([A[i]["em"] for i in sub]); mb = np.mean([B[i]["em"] for i in sub])
        print(f"{label:34s} {tt:20s} n={n} EM {ma:.3f} vs {mb:.3f} d={d.mean():+.3f} CI[{lo:+.3f},{hi:+.3f}] p~{p:.4f}")


for pair in sys.argv[1:]:
    a, b = pair.split(":")
    comp(a, b, f"{a.replace('reader_','').replace('.json','')} vs {b.replace('reader_','').replace('.json','')}")
