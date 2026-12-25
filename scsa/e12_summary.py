# -*- coding: utf-8 -*-
"""Summarise E12 (path-level scorer training): decoders on test for base / ctrl2 / chain / chainL scorers (final_*_metrics.json)
plus diagnostics (e12_diag_s42.json): candidate hit, forced-answer ceiling, per-class Star recall."""
import json, os
R = r"D:\scsa_work\runs"
S = {"base": "final2_s42_metrics.json", "ctrl2": "final_ctrl2_s42_metrics.json", "chain": "final_chain_s42_metrics.json", "chainL": "final_chainL_s42_metrics.json"}
DESC = {"base": "base scorer (seed 42)", "ctrl2": "control fine-tune, BCE only, lr 1e-4", "chain": "chain-listwise, lambda 0.01, sum cost, 1 epoch", "chainL": "chain-listwise, lambda 1e-3, per-edge cost"}
print("== decoders on test (recall; ALL / unseen structure), K=25/50/100")
for name, f in S.items():
    p = os.path.join(R, f)
    if not os.path.exists(p): print(f"{name:7s} (missing)"); continue
    m = json.load(open(p))
    row = []
    for st in ("topk", "star", "ecd"):
        row.append(st + " " + "/".join(f"{m[f'{K}|ALL'][st]['recall']:.3f}" for K in (25, 50, 100)) + " | uns " + "/".join(f"{m[f'{K}|unseen_graph_type'][st]['recall']:.3f}" for K in (25, 50, 100)))
    print(f"{name:7s} {DESC[name]:45s} " + "  ||  ".join(row))
p = os.path.join(R, "e12_diag_s42.json")
if os.path.exists(p):
    d = json.load(open(p))
    print("== diagnostics (ALL): candidate hit@1/5/10/100 | forced-answer ceiling@25/50/100 | answer reachable at depth 3")
    for name in S:
        k = f"{name}|ALL"
        if k not in d: continue
        r = d[k]
        print(f"{name:7s} hit " + "/".join(f"{r['hit'][str(x)]:.3f}" for x in (1, 5, 10, 100)) + " | ceiling " + "/".join(f"{r['ceiling'][str(K)]:.3f}" for K in (25, 50, 100)) + f" | reach {r['ans_reachable_D3']:.3f}")
    print("== per-class Star recall@50 (and ceiling)")
    classes = ["1seed_d1", "1seed_chain_d2", "1seed_chain_d3", "2seed_maxd1", "2seed_maxd2", "3+seed"]
    print(f"{'scorer':7s} " + " ".join(f"{c:>16s}" for c in classes))
    for name in S:
        k = f"{name}|class"
        if k not in d: continue
        print(f"{name:7s} " + " ".join(f"{d[k][c]['star']:.3f}/{d[k][c]['ceiling']:.3f}".rjust(16) for c in classes))
