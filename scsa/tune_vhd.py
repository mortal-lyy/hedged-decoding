# -*- coding: utf-8 -*-
"""Tune VHD on the hard-validation subset: shortlist size (vhd2), and (rho, eps, m) per K for both variants.
LLM stages are cached, so the grid over (rho, eps, m) costs no calls.

python tune_vhd.py --workers 6
"""
import argparse, json, pickle, time, numpy as np, concurrent.futures as cf
from collections import defaultdict
from vhd import Hyps, LLM, screen_paths, verify_chains, shortlist_for, rpool_from, posterior, assemble_vhd
from assemble import fill, evaluate

ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--pkl", default=r"D:\scsa_work\data\proc\hardval.pkl")
ap.add_argument("--scores", default=r"D:\scsa_work\runs\scores_hardval_s42.pkl"); ap.add_argument("--out", default=r"C:\Users\user\scsa\cfg_vhd.json")
args = ap.parse_args()
recs = [r for r in pickle.load(open(args.pkl, "rb")) if r["gold_mask"].sum() > 0 and r["seed_ids"]]
scores = pickle.load(open(args.scores, "rb")); llm = LLM("hardval_s42"); KS = [25, 50, 100]
t0 = time.time()
SETTINGS = [("vhd2", 10), ("vhd2", 20), ("vhd2", 30), ("vhd3", 10)]


def stages(r):
    H = Hyps(r, scores[r["id"]]); out = {"id": r["id"], "H": H, "S": {}, "picks": {}}
    picked, _ = screen_paths(llm, H, 50, 5); rpool = rpool_from(H, picked)
    for variant, n_e in SETTINGS:
        S = shortlist_for(H, variant, n_e, rpool, 10); picks, _ = verify_chains(llm, H, S)
        out["S"][(variant, n_e)] = S; out["picks"][(variant, n_e)] = picks
    return out


with cf.ThreadPoolExecutor(args.workers) as ex:
    data = list(ex.map(stages, recs))
llm.save(); print(f"llm stages done {time.time()-t0:.0f}s", flush=True)

results = {}
for variant, n_e in SETTINGS:
    ans_hit = np.mean([any(v in set(r["answer_ids"]) for v in o["picks"][(variant, n_e)][:1]) for r, o in zip(recs, data)])
    print(f"== {variant} n_e={n_e}: verified hit@1 {ans_hit:.3f}", flush=True)
    for rho in (0.5, 1.0, 2.0, 4.0):
        for eps in (0.0, 0.1, 0.2, 0.3, 0.5):
            for m in (3, 5, 10):
                rec_k = defaultdict(list)
                for r, o in zip(recs, data):
                    H = o["H"]; q = posterior(H, o["S"][(variant, n_e)], o["picks"][(variant, n_e)], rho=rho, eps=eps)
                    for k in KS:
                        order = assemble_vhd(H, q, 5, m, k); rec_k[k].append(evaluate(r, fill(order, scores[r["id"]], k), k)["recall"])
                results[(variant, n_e, rho, eps, m)] = {k: float(np.mean(v)) for k, v in rec_k.items()}
    print(f"   grid done {time.time()-t0:.0f}s", flush=True)
# ECD reference on hard-val
from assemble import expected_coverage_assembly
PRIOR = [0.74, 0.22, 0.035, 0.004, 0.001]
ref = defaultdict(list)
for r in recs:
    s = scores[r["id"]]
    for k in KS:
        m = 5 if k == 25 else 20
        order = expected_coverage_assembly(r["h"], r["t"], s, r["seed_ids"], np.array([PRIOR] * len(r["seed_ids"])), len(r["ent_labels"]), m, k, 5)
        ref[("ecd", k)].append(evaluate(r, fill(order, s, k), k)["recall"])
        ref[("topk", k)].append(evaluate(r, fill([int(i) for i in np.argsort(-s)], s, k), k)["recall"])
print("reference on hard-val: " + " ".join(f"{n}@{k}={np.mean(v):.3f}" for (n, k), v in sorted(ref.items())))
cfg = {}
for variant in ("vhd2", "vhd3"):
    best = {}
    for k in KS:
        cands = {key: v[k] for key, v in results.items() if key[0] == variant}
        b = max(cands, key=cands.get); best[str(k)] = {"n_e": b[1], "rho": b[2], "eps": b[3], "m": b[4], "hardval_recall": cands[b]}
        print(f"{variant} K={k}: best n_e={b[1]} rho={b[2]} eps={b[3]} m={b[4]} recall {cands[b]:.3f}")
    cfg[variant] = best
json.dump(cfg, open(args.out, "w"), indent=1); print("cfg written", args.out)
# also dump the full grid for the paper's ablation
json.dump({"|".join(map(str, k)): v for k, v in results.items()}, open(r"D:\scsa_work\runs\vhd_tune_grid_hardval.json", "w"))
