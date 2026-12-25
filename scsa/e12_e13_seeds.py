# -*- coding: utf-8 -*-
"""Three-seed summary of E12 hybrid decoding (path-aligned ranker + base scorer) and E13 learned hedged decoding on GTSQA test.
Reads runs\e12_hybrid2_test_m{10,20}_s{seed}.json and runs\lhd\metrics_{lhd_e2|pol_p1}_s{seed}.json (seed 42 uses lhd_e4/e2 and pol_p1)."""
import json, os, numpy as np
R = r"D:\scsa_work\runs"; L = os.path.join(R, "lhd")
SEEDS = (42, 43, 44); KS = (25, 50, 100)
CFG = {25: 10, 50: 20, 100: 20}   # hard-val-chosen m per K (seed 42); same for all seeds
rows = {}
def add(name, seed, K, split, val):
    rows.setdefault((name, K, split), {})[seed] = val
for s in SEEDS:
    for m in (10, 20):
        p = os.path.join(R, f"e12_hybrid2_test_m{m}_s{s}.json")
        if not os.path.exists(p): continue
        d = json.load(open(p))
        for K in KS:
            if CFG[K] != m: continue
            for split in ("ALL", "unseen_graph_type"):
                add("hybrid", s, K, split, d[f"chain|{m}|1.0|{split}"][str(K)])
                add("base_same_struct", s, K, split, d[f"base|{m}|1.0|{split}"][str(K)])
            for b in ("star", "ecd", "vhd"):
                v = d.get(f"chain|{m}|1.0|{K}|vs_{b}")
                if v: add(f"hybrid-{b}", s, K, "ALL", v[0])
    for name, fn in (("lhd", "lhd_e2"), ("policy", "pol_p1")):
        p = os.path.join(L, f"metrics_{fn}_s{s}.json")
        if not os.path.exists(p): continue
        d = json.load(open(p))["by_split"]
        for K in KS:
            for split in ("ALL", "unseen_graph_type"):
                add(name, s, K, split, d[f"{K}|{split}"]["lhd"])
                for ref in ("star", "ecd", "vhd", "fixed"):
                    if ref in d[f"{K}|{split}"]: add(ref, s, K, split, d[f"{K}|{split}"][ref])
            for b in ("star", "fixed", "vhd"):
                v = d[f"{K}|ALL"].get(f"lhd-{b}")
                if v: add(f"{name}-{b}", s, K, "ALL", v[0])
def fmt(name, K, split="ALL"):
    v = rows.get((name, K, split), {})
    if not v: return "   —   "
    a = np.array([v[s] for s in SEEDS if s in v])
    return f"{a.mean():.3f}±{a.std():.3f}" if len(a) > 1 else f"{a.mean():.3f}      "
print("GTSQA test recall, mean±std over seeds " + ",".join(str(s) for s in SEEDS if any(s in v for v in rows.values())))
print(f"{'method':22s} " + " ".join(f"{'K='+str(K):>13s}" for K in KS) + " | unseen structure " + " ".join(f"{'K='+str(K):>13s}" for K in KS))
for name in ("star", "ecd", "fixed", "vhd", "base_same_struct", "hybrid", "lhd", "policy"):
    print(f"{name:22s} " + " ".join(fmt(name, K) for K in KS) + " | " + " ".join(fmt(name, K, "unseen_graph_type") for K in KS))
print("paired differences (mean over seeds of per-seed mean differences)")
for name in ("hybrid-star", "hybrid-ecd", "hybrid-vhd", "lhd-star", "lhd-fixed", "lhd-vhd", "policy-star", "policy-fixed", "policy-vhd"):
    cells = []
    for K in KS:
        v = rows.get((name, K, "ALL"), {})
        cells.append((f"{np.mean([v[s] for s in v]):+.3f} (n={len(v)})" if v else "—").ljust(14))
    print(f"{name:22s} " + " ".join(cells))
json.dump({f"{k[0]}|{k[1]}|{k[2]}": v for k, v in rows.items()}, open(os.path.join(R, "e12_e13_seeds_summary.json"), "w"), indent=1)
