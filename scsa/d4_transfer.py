# -*- coding: utf-8 -*-
"""D4: why does recall convert to accuracy at different rates?  For each method (K=50, seed 42) bucket questions by
 (i) recall of the selection, (ii) position of the first reference triple in the selection order (the prompt lists paths
 in gain order, so early = the correct chain appears near the top), (iii) whether the answer entity is among the first 10 triples.
Reports reader EM-Hits per bucket.  python d4_transfer.py"""
import json, pickle, numpy as np
from collections import defaultdict
from assemble import evaluate
R = r"D:\scsa_work\runs"
recs = {r["id"]: r for r in pickle.load(open(r"D:\scsa_work\data\proc\test.pkl", "rb")) if r["gold_mask"].sum() > 0 and r["seed_ids"]}
METHODS = {"star": (f"{R}\\final2_s42_sel.pkl", "star", f"{R}\\readerD_star_50_r1.json"),
           "hybrid": (f"{R}\\sel_hyb_chain_m20_s42.pkl", "hyb", f"{R}\\readerD_hyb_50_r1.json"),
           "lhdL": (f"{R}\\lhd\\sel_lhdL_s42.pkl", "lhd", f"{R}\\readerD_lhdL_50_s42.json"), "lhdB": (f"{R}\\lhd\\sel_lhdB_s42.pkl", "lhd", f"{R}\\readerD_lhdB_50_s42.json"), "stack": (f"{R}\\sel_vhdS_s42.pkl", "vhdS", f"{R}\\readerD_vhdS_50_s42.json"),
           "vhd": (f"{R}\\sel_vhd_s42.pkl", "vhd3", f"{R}\\readerD_vhd3_50_r1.json")}
K = 50
out = {}
for name, (sp, st, rp) in METHODS.items():
    sel = pickle.load(open(sp, "rb")); rd = json.load(open(rp, encoding="utf-8"))
    rows = []
    for q, r in recs.items():
        if q not in sel or str(q) not in rd: continue
        s = sel[q][(st, K)]; gold = r["gold_mask"]; ans = set(r["answer_ids"])
        rec_ = evaluate(r, s, K)["recall"]
        first_gold = next((i for i, t in enumerate(s) if gold[t]), K)
        first_ans = next((i for i, t in enumerate(s) if r["h"][t] in ans or r["t"][t] in ans), K)
        em = str(rd[str(q)]["em"]) == "True"
        rows.append((rec_, first_gold, first_ans, em))
    rows = np.array(rows, dtype=float)
    d = {}
    d["n"] = len(rows); d["em"] = rows[:, 3].mean(); d["recall"] = rows[:, 0].mean()
    d["em|recall=1"] = rows[rows[:, 0] >= 0.999, 3].mean(); d["share recall=1"] = (rows[:, 0] >= 0.999).mean()
    d["em|recall<1"] = rows[rows[:, 0] < 0.999, 3].mean()
    for lo, hi in ((0, 5), (5, 15), (15, 50), (50, 51)):
        m = (rows[:, 2] >= lo) & (rows[:, 2] < hi); d[f"em|answer first seen at [{lo},{hi})"] = rows[m, 3].mean() if m.any() else float("nan"); d[f"share [{lo},{hi})"] = m.mean()
    d["mean first-answer position (answer present)"] = rows[rows[:, 2] < K, 2].mean()
    d["mean first-gold position (gold present)"] = rows[rows[:, 1] < K, 1].mean()
    out[name] = {k: float(v) for k, v in d.items()}
    print(f"== {name}: n={d['n']} recall {d['recall']:.3f} EM {d['em']:.3f} | EM when recall=1: {d['em|recall=1']:.3f} (share {d['share recall=1']:.2f}) | EM when recall<1: {d['em|recall<1']:.3f}")
    print("   EM by position of first answer-bearing triple: " + " | ".join(f"[{lo},{hi}) {d[f'em|answer first seen at [{lo},{hi})']:.3f} ({d[f'share [{lo},{hi})']:.2f})" for lo, hi in ((0, 5), (5, 15), (15, 50), (50, 51))) +
          f" | mean pos answer {d['mean first-answer position (answer present)']:.1f}, gold {d['mean first-gold position (gold present)']:.1f}")
json.dump(out, open(f"{R}\\d4_transfer_final_s42.json", "w"), indent=1)
