# -*- coding: utf-8 -*-
"""Final reader/stacking summary for the main method (label objective)."""
import json, os, numpy as np
R = r"D:\scsa_work\runs"; rng = np.random.default_rng(0)
def load(n):
    p = os.path.join(R, n + ".json")
    if not os.path.exists(p): return None
    d = json.load(open(p, encoding="utf-8"))
    if any(v.get("error") for v in d.values()): return None
    return {k: str(v["em"]) == "True" for k, v in d.items()}
def ms(v): a = np.array(v); return f"{a.mean():.3f}±{a.std():.3f} (n={len(a)})" if len(a) else "—"
def ci(a, b):
    ids = [k for k in a if k in b]; d = np.array([float(a[k]) - float(b[k]) for k in ids]); bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
    return f"{d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f},{np.percentile(bs, 97.5):+.3f}]"
out = {}
print("== DeepSeek EM @25 / @50, 3 seeds")
for name, pat in (("main lhdL (label obj.)", "readerD_lhdL_{K}_s{s}"), ("lhdU (recall obj.)", "readerD_lhdU_{K}_s{s}"), ("hybrid", "readerD_hyb_{K}_{t}"), ("stack", "readerD_vhdS_{K}_s{s}")):
    cells = []
    for K in (25, 50):
        vals = []
        for s in (42, 43, 44):
            t = "r1" if s == 42 else f"s{s}"; h = load(pat.format(K=K, s=s, t=t))
            if h: vals.append(float(np.mean(list(h.values()))))
        cells.append(ms(vals)); out[f"{name}|{K}"] = vals
    print(f"{name:24s} " + " | ".join(cells))
print("vhd s42:", " / ".join(f"{np.mean(list(load(f'readerD_vhd3_{K}_r1').values())):.3f}" for K in (25, 50)), "| star s42:", " / ".join(f"{np.mean(list(load(f'readerD_star_{K}_r1').values())):.3f}" for K in (25, 50)))
print("== paired CIs seed 42")
for a, b in (("readerD_lhdL_50_s42", "readerD_star_50_r1"), ("readerD_lhdL_50_s42", "readerD_vhd3_50_r1"), ("readerD_lhdL_25_s42", "readerD_vhd3_25_r1"), ("readerD_lhdL_25_s42", "readerD_star_100_r1"), ("readerD_vhdS_50_s42", "readerD_vhd3_50_r1"), ("readerD_vhdS_25_s42", "readerD_vhd3_25_r1")):
    A = load(a); B = load(b)
    if A and B: s = ci(A, B); out[f"ci|{a}-{b}"] = s; print(a, "-", b, s)
q = {n: float(np.mean(list(load(n).values()))) for n in ("readerQ_star_25", "readerQ_star_50", "readerQ_vhd3_25", "readerQ_vhd3_50", "readerQ_lhdU_25", "readerQ_lhdU_50", "readerQ_lhdL_25", "readerQ_lhdL_50", "readerQ_vhdS_25", "readerQ_vhdS_50") if load(n)}
out["qwen"] = q; print("== Qwen seed 42: " + ", ".join(f"{k}={v:.3f}" for k, v in q.items()))
print("== stacking recall 3 seeds")
for K in (25, 50, 100):
    v = []; u = []
    for s in (42, 43, 44):
        p = os.path.join(R, f"vhdS_gtsqa_s{s}_metrics.json")
        if os.path.exists(p): m = json.load(open(p))["by_split"]; v.append(m[f"{K}|ALL"]["recall"]); u.append(m[f"{K}|unseen_graph_type"]["recall"])
    out[f"stack|{K}"] = v; out[f"stack_unseen|{K}"] = u; print(f"K={K}: {ms(v)} | unseen {ms(u)}")
json.dump(out, open(os.path.join(R, "final_readers_stack_summary.json"), "w"), indent=1)
