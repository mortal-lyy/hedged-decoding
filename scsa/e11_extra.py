# -*- coding: utf-8 -*-
"""Extra numbers for the paper's VHD sections: per-structure-class recall of VHD (seed 42), tuning-grid summary on hard-val,
and the label-only screening pilot numbers.  Writes D:\\scsa_work\\runs\\vhd_paper_extras.json."""
import json, pickle, numpy as np, os
from collections import defaultdict
from assemble import evaluate

R = r"D:\scsa_work\runs"
test = [r for r in pickle.load(open(r"D:\scsa_work\data\proc\test.pkl", "rb")) if r["gold_mask"].sum() > 0 and r["seed_ids"]]
sel_v = pickle.load(open(os.path.join(R, "sel_vhd_s42.pkl"), "rb")); sel_b = pickle.load(open(os.path.join(R, "final2_s42_sel.pkl"), "rb"))


def cls(r):
    d = r["sketch"]["seed_depths"]; n = len(r["seed_ids"])
    if n == 1:
        return "1seed_d1" if d[0] <= 1 else ("1seed_chain_d2" if d[0] == 2 else "1seed_chain_d3")
    if n == 2:
        return "2seed_maxd1" if max(d) <= 1 else "2seed_maxd2"
    return "3+seed"


out = {"class": {}, "class_n": {}}
agg = defaultdict(list)
for r in test:
    c = cls(r)
    for k in (25, 50, 100):
        for st, S in (("topk", sel_b), ("star", sel_b), ("ecd", sel_b), ("vhd2", sel_v), ("vhd3", sel_v)):
            if r["id"] in S and (st, k) in S[r["id"]]:
                agg[(st, k, c)].append(evaluate(r, S[r["id"]][(st, k)], k)["recall"])
for (st, k, c), v in agg.items():
    out["class"][f"{st}|{k}|{c}"] = float(np.mean(v)); out["class_n"][c] = len(v)
print("class sizes", out["class_n"])
for k in (25, 50, 100):
    print(f"K={k}: " + " | ".join(f"{c}: " + " ".join(f"{st}={out['class'].get(f'{st}|{k}|{c}', float('nan')):.3f}" for st in ("topk", "star", "ecd", "vhd2", "vhd3")) for c in ("1seed_d1", "1seed_chain_d2", "1seed_chain_d3", "2seed_maxd1", "2seed_maxd2", "3+seed")))

# tuning grid summary (hard-val): effect of eps and shortlist size
G = json.load(open(os.path.join(R, "vhd_tune_grid_hardval.json")))
tune = {}
for key, v in G.items():
    variant, n_e, rho, eps, m = key.split("|"); tune[(variant, int(n_e), float(rho), float(eps), int(m))] = v
out["tune"] = {}
for variant, n_e in (("vhd2", 10), ("vhd2", 20), ("vhd2", 30), ("vhd3", 10)):
    for eps in (0.0, 0.1, 0.3, 0.5):
        v = tune.get((variant, n_e, 0.5, eps, 10))
        if v: out["tune"][f"{variant}|n_e={n_e}|eps={eps}"] = {k: float(x) for k, x in v.items()}
for key, v in out["tune"].items(): print(key, {k: round(x, 3) for k, x in v.items()})

# label-only screening pilot on hard-val (e10d) and chain pilot (e10k)
d = json.load(open(os.path.join(R, "e10d_verifier_pilot_hardval.json")))
out["pilot_hardval"] = {"pc_hit5": float(np.mean([o["pc_hit"]["5"] for o in d])), "labels_hit5": float(np.mean([o["A_hit"]["5"] for o in d])),
                        "chain_pc10_hit1": float(np.mean([o["B_pc"]["1"] for o in d])), "pc_hit1": float(np.mean([o["pc_hit"]["1"] for o in d]))}
d = json.load(open(os.path.join(R, "e10k_chain_pilot_hardval.json")))
out["pilot_hardval"].update({"chain_pc20_hit1": float(np.mean([o["b_pc20"]["hit1"] for o in d])), "chain_union_hit1": float(np.mean([o["c_union"]["hit1"] for o in d])),
                             "union_cov": float(np.mean([o["c_cov"] for o in d])), "pc20_hit": float(np.mean([o["pc_hit"]["20"] for o in d]))})
print("pilot", out["pilot_hardval"])
# tokens and verification stats by split for vhd3 / vhd2 (seed 42) are in the metrics files; copy the summary
for v in ("vhd2", "vhd3"):
    M = json.load(open(os.path.join(R, f"{v}_gtsqa_s42_metrics.json"))); out[f"{v}_llm"] = M["llm"]
json.dump(out, open(os.path.join(R, "vhd_paper_extras.json"), "w"), indent=1)
print("written")
