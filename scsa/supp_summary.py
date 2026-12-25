# -*- coding: utf-8 -*-
"""Supplement summary: (1) per-budget training (lhdK), (2) CWQ learned weights (recall vs label objective), (3) GTSQA label objective,
(4) stacking 3 seeds + readers. Three-seed mean±std, GTSQA/CWQ test."""
import json, os, numpy as np
R = r"D:\scsa_work\runs"; L = os.path.join(R, "lhd"); SEEDS = (42, 43, 44); KS = (25, 50, 100)
def ms(vals): a = np.array(vals); return f"{a.mean():.3f}±{a.std():.3f}" if len(a) > 1 else (f"{a.mean():.3f}" if len(a) else "—")
def by_split(p): return json.load(open(p))["by_split"] if os.path.exists(p) else None
print("== (1) GTSQA: joint-K training vs per-budget training (lhdK), and label objective (lhdL); recall ALL / unseen structure")
for name, pat in (("lhdU (joint K)", "metrics_lhdU_s{s}.json"), ("lhdK (one net per K)", None), ("lhdL (label objective)", "metrics_lhdL_s{s}.json"), ("fixed", "metrics_lhdU_s{s}.json"), ("vhd", "metrics_lhdU_s{s}.json")):
    cells = []
    for split in ("ALL", "unseen_graph_type"):
        for K in KS:
            vals = []
            for s in SEEDS:
                p = os.path.join(L, pat.format(s=s)) if pat else os.path.join(L, f"metrics_lhdK{K}_s{s}.json")
                d = by_split(p)
                if d is None: continue
                key = {"fixed": "fixed", "vhd": "vhd"}.get(name, "lhd"); vals.append(d[f"{K}|{split}"][key])
            cells.append(ms(vals))
    print(f"{name:24s} " + " ".join(c.rjust(12) for c in cells))
print("== (2) CWQ (2,831): learned weights with recall objective (lhdU_cwq) vs label objective (lhdL_cwq) vs fixed/star/ecd/vhd")
for name, pat, key in (("star", "metrics_lhdU_cwq_s{s}.json", "star"), ("ecd", "metrics_lhdU_cwq_s{s}.json", "ecd"), ("fixed (cwq_val)", "metrics_lhdU_cwq_s{s}.json", "fixed"), ("vhd", "metrics_lhdU_cwq_s{s}.json", "vhd"),
                       ("lhdU_cwq (recall obj.)", "metrics_lhdU_cwq_s{s}.json", "lhd"), ("lhdL_cwq (label obj.)", "metrics_lhdL_cwq_s{s}.json", "lhd")):
    cells = []
    for K in KS:
        vals = [by_split(os.path.join(L, pat.format(s=s)))[f"{K}|ALL"][key] for s in SEEDS if by_split(os.path.join(L, pat.format(s=s)))]
        cells.append(ms(vals))
    print(f"{name:24s} " + " ".join(c.rjust(12) for c in cells))
hyb = {K: [json.load(open(os.path.join(R, f"c1_hybrid_cwq_m{m}_s{s}.json")))[f"chain|{m}|1.0|ALL"][str(K)] for s in SEEDS] for K, m in ((25, 5), (50, 10), (100, 20))}
print(f"{'hybrid (fixed w + ranker)':24s} " + " ".join(ms(hyb[K]).rjust(12) for K in KS))
print("== (3) stacking (ranker shortlist + VHD), 3 seeds, recall ALL / unseen; verifier diagnostics")
for K in KS:
    vals = []; uns = []
    for s in SEEDS:
        p = os.path.join(R, f"vhdS_gtsqa_s{s}_metrics.json")
        if os.path.exists(p): m = json.load(open(p)); vals.append(m["by_split"][f"{K}|ALL"]["recall"]); uns.append(m["by_split"][f"{K}|unseen_graph_type"]["recall"])
    print(f"K={K:3d} stack {ms(vals)} | unseen {ms(uns)}")
for s in SEEDS:
    p = os.path.join(R, f"vhdS_gtsqa_s{s}_metrics.json")
    if os.path.exists(p): l = json.load(open(p))["llm"]; print(f"  seed {s}: shortlist hit {l['S_hit']:.3f} verified@1 {l['v_hit1']:.3f} tokens {l['tokR_mean']+l['tokB_mean']:.0f}")
print("== (4) DeepSeek EM-Hits @25/@50, 3 seeds")
def em(n):
    p = os.path.join(R, n + ".json")
    if not os.path.exists(p): return None
    d = json.load(open(p, encoding="utf-8")); return np.mean([str(v["em"]) == "True" for v in d.values()])
for name, files in (("hybrid", ["readerD_hyb_{K}_r1", "readerD_hyb_{K}_s43", "readerD_hyb_{K}_s44"]), ("lhdU", ["readerD_lhdU_{K}_s42", "readerD_lhdU_{K}_s43", "readerD_lhdU_{K}_s44"]), ("stack", ["readerD_vhdS_{K}_s42", "readerD_vhdS_{K}_s43", "readerD_vhdS_{K}_s44"])):
    cells = []
    for K in (25, 50):
        vals = [em(f.format(K=K)) for f in files]; vals = [v for v in vals if v is not None]; cells.append(ms(vals) + f" (n={len(vals)})")
    print(f"{name:10s} " + "  ".join(cells))
print("vhd (seed 42): " + "  ".join(f"{em(f'readerD_vhd3_{K}_r1'):.3f}" for K in (25, 50)) + " | star (seed 42): " + "  ".join(f"{em(f'readerD_star_{K}_r1'):.3f}" for K in (25, 50)))
