# -*- coding: utf-8 -*-
"""H1: decoding cost per question of the final system on the 400-question GTSQA subset (test_sub400.pkl): hypothesis set + features
(base + ranker), weight network forward, inclusion + greedy + fill. Ranker inference itself = one extra scorer forward (same as scorer).
python h1_timing.py"""
import pickle, time, json, numpy as np, torch
from lhd_build import work as build_work, _G as BG
from lhd_train import LHD, tensorize, order_from, include_mask
from assemble import fill
R = r"D:\scsa_work\runs"
recs = pickle.load(open(r"D:\scsa_work\data\proc\test_sub400.pkl", "rb"))
scores = pickle.load(open(f"{R}\\scores_full_gte_test_s42.pkl", "rb")); rank = pickle.load(open(f"{R}\\rank\\rank_test_s42.pkl", "rb"))
BG["recs"] = {r["id"]: r for r in recs}; BG["scores"] = scores; BG["rank"] = rank
ck = torch.load(f"{R}\\lhd\\lhdU_s42.pt", map_location="cpu", weights_only=False)
model = LHD(len(ck["mu"]), len(ck["qmu"]), ck["hid"], ck["use_temp"], ck.get("structured", False)); model.load_state_dict(ck["state"]); model.eval()
mu, sd, qmu, qsd = [torch.from_numpy(ck[k]) for k in ("mu", "sd", "qmu", "qsd")]
t_build, t_net, t_dec = [], [], []
with torch.no_grad():
    for r in recs:
        if r["gold_mask"].sum() == 0 or not r["seed_ids"] or r["id"] not in scores: continue
        t0 = time.perf_counter(); qid, q = build_work((r["id"], 20)); t1 = time.perf_counter()
        T = tensorize(q, "cpu")
        if T is None: continue
        w, _, _ = model((T["X"] - mu) / sd, (T["q"] - qmu) / qsd, T["X"]); t2 = time.perf_counter()
        order = order_from(w, T["M"], T["U"], eps=ck.get("eps", 0.01)); sel = fill(order, scores[r["id"]], 100); t3 = time.perf_counter()
        t_build.append(t1 - t0); t_net.append(t2 - t1); t_dec.append(t3 - t2)
ms = lambda v: dict(mean=float(np.mean(v) * 1000), median=float(np.median(v) * 1000), p95=float(np.percentile(v, 95) * 1000))
out = {"n": len(t_build), "hypotheses+features (base+ranker Dijkstra)": ms(t_build), "weight network": ms(t_net), "inclusion+greedy+fill": ms(t_dec), "total_cpu_ms_mean": float((np.mean(t_build) + np.mean(t_net) + np.mean(t_dec)) * 1000)}
print(json.dumps(out, indent=1)); json.dump(out, open(f"{R}\\h1_timing_s42.json", "w"), indent=1)
