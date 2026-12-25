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
        d = np.array([float(A[i]["em"]) - float(B[i]["em"]) for i in sub]); n = len(d)
        boots = np.array([d[rng.integers(0, n, n)].mean() for _ in range(2000)])
        lo, hi = np.percentile(boots, [2.5, 97.5]); p = (boots <= 0).mean() if d.mean() > 0 else (boots >= 0).mean()
        ma = np.mean([A[i]["em"] for i in sub]); mb = np.mean([B[i]["em"] for i in sub])
        print(f"{label:28s} {tt:20s} n={n} EM {ma:.3f} vs {mb:.3f} d={d.mean():+.3f} CI[{lo:+.3f},{hi:+.3f}] p~{p:.4f}")


for a, b, lab in [("reader_scsa_mix_50.json", "reader_scsa_50.json", "mix@50 vs scsa@50"),
                  ("reader_scsa_mix_50.json", "reader_scsa_oracle_50.json", "mix@50 vs oracle@50"),
                  ("reader_scsa_mix_50.json", "reader_star_50.json", "mix@50 vs star@50"),
                  ("reader_scsa_mix_25.json", "reader_topk_100.json", "mix@25 vs topk@100"),
                  ("reader_scsa_mix_25.json", "reader_scsa_50.json", "mix@25 vs scsa@50")]:
    comp(a, b, lab)
