# -*- coding: utf-8 -*-
"""Z21: Qwen-reader claims for GTSQA with seeds 42/43/44 (s42 files predate z20).

Cells (paired bootstrap over questions, Holm within the family):
  Qwen L25>topk25 (seeds 42-44 avg vs readerQ_topk_25)
  Qwen L50>topk50 (seeds 42-44 avg vs readerQ_topk_50)
  Qwen vhdS25>L25 (seeds 42-44 avg vs seeds 42-44 avg)
  Qwen vhdS50>L50
  Qwen L50>L25 (budget)

python z21_qwen_ci.py
"""
import json, os, pickle
import numpy as np

import z13_ci as Z

ROOT = Z.ROOT
OUT = os.path.join(ROOT, "ext", "z21_qwen_claims.json")


def avg_reader(names):
    sets = [Z.reader_em(n) for n in names]
    sets = [s for s in sets if s]
    if not sets: return None
    ids = sorted(set.intersection(*[set(s) for s in sets]))
    return {i: float(np.mean([s[i] for s in sets])) for i in ids}, len(sets)


def pair(na, nb, keep=None):
    A = avg_reader(na); B = avg_reader(nb)
    if not A or not B: return None
    ids = sorted(set(A[0]) & set(B[0]))
    if keep is not None: ids = [i for i in ids if int(i) in keep]
    if not ids: return None
    d = Z.boot(np.array([A[0][i] for i in ids]), np.array([B[0][i] for i in ids]))
    d["n_runs_a"] = A[1]; d["n_runs_b"] = B[1]
    return d


def mean_of(names, keep):
    A = avg_reader(names)
    if not A: return None
    ids = [i for i in A[0] if int(i) in keep]
    return dict(em=float(np.mean([A[0][i] for i in ids])), n=len(ids), runs=A[1])


def main():
    keep = Z.gold_ids("test.pkl")
    fam = {}
    fam["Qwen L25>topk25"] = pair(["readerQ_lhdL_25", "readerQ_lhdL_25_s43", "readerQ_lhdL_25_s44"],
                                  ["readerQ_topk_25"], keep)
    fam["Qwen L50>topk50"] = pair(["readerQ_lhdL_50", "readerQ_lhdL_50_s43", "readerQ_lhdL_50_s44"],
                                  ["readerQ_topk_50"], keep)
    fam["Qwen vhdS25>L25"] = pair(["readerQ_vhdS_25", "readerQ_vhdS_25_s43", "readerQ_vhdS_25_s44"],
                                  ["readerQ_lhdL_25", "readerQ_lhdL_25_s43", "readerQ_lhdL_25_s44"], keep)
    fam["Qwen vhdS50>L50"] = pair(["readerQ_vhdS_50", "readerQ_vhdS_50_s43", "readerQ_vhdS_50_s44"],
                                  ["readerQ_lhdL_50", "readerQ_lhdL_50_s43", "readerQ_lhdL_50_s44"], keep)
    fam["Qwen L50>L25"] = pair(["readerQ_lhdL_50", "readerQ_lhdL_50_s43", "readerQ_lhdL_50_s44"],
                               ["readerQ_lhdL_25", "readerQ_lhdL_25_s43", "readerQ_lhdL_25_s44"], keep)
    fam = {k: v for k, v in fam.items() if v}
    if fam:
        adj = Z.holm([fam[k]["p"] for k in fam])
        for k, a in zip(fam, adj): fam[k]["p_holm"] = float(a)
    print("== Qwen GTSQA claims")
    for k, v in fam.items():
        print(f"  {k:18s} {v['diff']:+.4f} [{v['lo']:+.4f},{v['hi']:+.4f}] p={v['p']:.2g} "
              f"holm={v.get('p_holm', float('nan')):.2g} runs={v['n_runs_a']}/{v['n_runs_b']}")

    means = {}
    for n in ["readerQ_topk_25", "readerQ_topk_50",
              "readerQ_lhdL_25", "readerQ_lhdL_25_s43", "readerQ_lhdL_25_s44",
              "readerQ_lhdL_50", "readerQ_lhdL_50_s43", "readerQ_lhdL_50_s44",
              "readerQ_vhdS_25", "readerQ_vhdS_25_s43", "readerQ_vhdS_25_s44",
              "readerQ_vhdS_50", "readerQ_vhdS_50_s43", "readerQ_vhdS_50_s44"]:
        m = mean_of([n], keep)
        if m: means[n] = m
    print("\n== per-file EM (gold questions)")
    for n, m in means.items():
        print(f"  {n:26s} EM={m['em']:.4f} n={m['n']}")
    json.dump(dict(family=fam, means=means), open(OUT, "w"), indent=1)
    print("\nsaved", OUT)


if __name__ == "__main__":
    main()
