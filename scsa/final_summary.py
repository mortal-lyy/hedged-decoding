# -*- coding: utf-8 -*-
"""Final three-seed summary (GTSQA test) for the main table: Top-K, Star, ECD, fixed cfg (hard-val), VHD, hybrid (val-chosen m), lhd (path cost),
lhdU (learned weights + ranker posterior), stacking (seed 42 only), Qwen verifier (seed 42 only); plus CWQ three seeds."""
import json, os, numpy as np
R = r"D:\scsa_work\runs"; L = os.path.join(R, "lhd"); SEEDS = (42, 43, 44); KS = (25, 50, 100); M_K = {25: 10, 50: 20, 100: 20}
rows = {}
def add(name, s, K, split, v): rows.setdefault((name, K, split), {})[s] = v
for s in SEEDS:
    for name, fn in (("lhd", "lhd_e2"), ("lhdU", "lhdU"), ("policy", "pol_p1")):
        p = os.path.join(L, f"metrics_{fn}_s{s}.json")
        if not os.path.exists(p): continue
        d = json.load(open(p))["by_split"]
        for K in KS:
            for split in ("ALL", "in_distribution", "unseen_relation_type", "unseen_graph_type"):
                add(name, s, K, split, d[f"{K}|{split}"]["lhd"])
                for ref in ("topk", "star", "ecd", "vhd", "fixed"):
                    if ref in d[f"{K}|{split}"]: add(ref, s, K, split, d[f"{K}|{split}"][ref])
    for K in KS:
        p = os.path.join(R, f"e12_hybrid2_test_m{M_K[K]}_s{s}.json")
        if os.path.exists(p):
            d = json.load(open(p))
            for split in ("ALL", "in_distribution", "unseen_relation_type", "unseen_graph_type"):
                add("hybrid", s, K, split, d[f"chain|{M_K[K]}|1.0|{split}"][str(K)])
for name, fn in (("stack(ranker+VHD)", "vhdS_gtsqa_s42_metrics.json"), ("stack-noRP(ranker20+verify)", "vhdS2_gtsqa_s42_metrics.json"), ("VHD-Qwen-verifier", "vhdQ_gtsqa_s42_metrics.json")):
    p = os.path.join(R, fn)
    if os.path.exists(p):
        d = json.load(open(p))["by_split"]
        for K in KS:
            for split in ("ALL", "in_distribution", "unseen_relation_type", "unseen_graph_type"):
                if f"{K}|{split}" in d: add(name, 42, K, split, d[f"{K}|{split}"]["recall"])
p = os.path.join(R, "llmrr_gtsqa_s42_metrics.json")
if os.path.exists(p):
    d = json.load(open(p))
    for K in (25, 50):
        for split in ("ALL", "in_distribution", "unseen_relation_type", "unseen_graph_type"):
            add("LLM-rerank-top100", 42, K, split, d[f"{K}|{split}"]["recall"])
def fmt(name, K, split):
    v = rows.get((name, K, split), {})
    if not v: return "   —   "
    a = np.array([v[s] for s in SEEDS if s in v])
    return f"{a.mean():.3f}±{a.std():.3f}" if len(a) > 1 else f"{a.mean():.3f} (s42)"
order = ["topk", "star", "ecd", "fixed", "LLM-rerank-top100", "vhd", "VHD-Qwen-verifier", "hybrid", "lhd", "policy", "lhdU", "stack-noRP(ranker20+verify)", "stack(ranker+VHD)"]
for split in ("ALL", "unseen_graph_type"):
    print(f"== GTSQA test recall, {split}, mean±std over 3 seeds (single-seed entries marked)")
    for n in order:
        if any((n, K, split) in rows for K in KS): print(f"{n:30s} " + " ".join(fmt(n, K, split).rjust(14) for K in KS))
# CWQ
print("== CWQ test recall (2,831 in-graph), mean±std over 3 seeds")
cw = {}
for s in SEEDS:
    for K, m in ((25, 5), (50, 10), (100, 20)):
        p = os.path.join(R, f"c1_hybrid_cwq_m{m}_s{s}.json")
        if os.path.exists(p):
            d = json.load(open(p)); cw.setdefault(("hybrid", K), {})[s] = d[f"chain|{m}|1.0|ALL"][str(K)]
    p = os.path.join(R, "e11_summary.json")
E = json.load(open(os.path.join(R, "e11_summary.json")))["cwq"]
for s in SEEDS:
    for K in KS:
        for st in ("topk", "star", "ecd", "vhd3"): cw.setdefault((st, K), {})[s] = E[str(s)][f"{st}|{K}"]
for n in ("topk", "star", "ecd", "vhd3", "hybrid"):
    print(f"{n:30s} " + " ".join((lambda v: f"{np.mean(list(v.values())):.3f}±{np.std(list(v.values())):.3f}" if v else "—")(cw.get((n, K), {})).rjust(14) for K in KS))
json.dump({f"{k[0]}|{k[1]}|{k[2]}": v for k, v in rows.items()} | {f"cwq|{k[0]}|{k[1]}": v for k, v in cw.items()}, open(os.path.join(R, "final_summary_seeds.json"), "w"), indent=1)
