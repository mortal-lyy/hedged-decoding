# -*- coding: utf-8 -*-
"""A6+A7: hedge temperature sweep and budget sweep with equivalent-budget accounting.

tau: w_h -> w_h^(1/tau) renormalized (tau=inf -> uniform over masked hypotheses). Small tau = concentrate on MAP.
budget: K in BKS, one order recomputed per K from the tau=1 weights.
equivalent budget: per question, smallest K' with topk recall >= method recall at K=50.

python p4_sweep.py
"""
import argparse, json, pickle
from collections import defaultdict
import numpy as np
import torch
from assemble import fill
from lhd_train import LHD, include_mask

TAUS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, float("inf"))
BKS = (10, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default=r"D:\scsa_work\runs\lhd\featsU_test_s42.pkl")
    ap.add_argument("--scores", default=r"D:\scsa_work\runs\scores_full_gte_test_s42.pkl")
    ap.add_argument("--ckpt", default=r"D:\scsa_work\runs\lhd\lhdU_s42.pt")
    ap.add_argument("--out", default=r"D:\scsa_work\runs\ext\p4_sweep_s42.json")
    args = ap.parse_args()
    feats = pickle.load(open(args.feats, "rb")); scores = pickle.load(open(args.scores, "rb"))
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = LHD(len(ck["mu"]), len(ck["qmu"]), ck["hid"], ck["use_temp"], ck.get("structured", False))
    model.load_state_dict(ck["state"]); model.eval()
    mu, sd, qmu, qsd = [torch.from_numpy(ck[k]) for k in ("mu", "sd", "qmu", "qsd")]
    eps = ck.get("eps", 0.01)
    qids = [q for q in feats if q in scores and feats[q]["hyps"]]

    tau_acc = defaultdict(lambda: defaultdict(list)); bud_acc = defaultdict(lambda: defaultdict(list))
    byamb = defaultdict(lambda: defaultdict(list))
    perq = {}
    with torch.no_grad():
        for qi, qid in enumerate(qids):
            q = feats[qid]; hy = q["hyps"]; s = scores[qid]; gold = set(q["gold"])
            X = torch.from_numpy(np.stack([h["feats"] for h in hy])); qf = torch.from_numpy(q["qfeats"])
            w, _, _ = model((X - mu) / sd, (qf - qmu) / qsd, X)
            m = include_mask(w, eps).numpy(); wn = w.numpy() * m
            wn = wn / wn.sum() if wn.sum() > 0 else w.numpy()
            amb = min(int(q["qfeats"][3]), 3); nseed = min(int(q["qfeats"][0]), 3)
            perq[qid] = {}
            topk_sorted = [int(i) for i in np.argsort(-s)]
            for tau in TAUS:
                wt = np.ones_like(wn) * (wn > 0) if np.isinf(tau) else np.power(np.maximum(wn, 1e-12), 1.0 / tau)
                wt = wt / wt.sum()
                g = defaultdict(float)
                for hi, h in enumerate(hy):
                    for t in h["tids"]: g[t] += wt[hi] / len(h["tids"])
                order = [int(t) for t, _ in sorted(g.items(), key=lambda kv: -kv[1])]
                for K in (25, 50, 100):
                    T = fill(order, s, K); Ts = set(T); hit = sum(1 for t in gold if t in Ts)
                    r = hit / len(gold) if gold else np.nan; gf = float(all(t in Ts for t in gold)) if gold else np.nan
                    for a in (tau_acc[f"{tau}|{K}"], byamb[(tau, K, amb)], byamb[(tau, K, 4 + nseed)]):
                        a["r"].append(r); a["g"].append(gf)
            # budget sweep at tau=1
            g = defaultdict(float)
            for hi, h in enumerate(hy):
                for t in h["tids"]: g[t] += wn[hi] / len(h["tids"])
            order = [int(t) for t, _ in sorted(g.items(), key=lambda kv: -kv[1])]
            for K in BKS:
                T = fill(order, s, K); Ts = set(T); hit = sum(1 for t in gold if t in Ts)
                r = hit / len(gold) if gold else np.nan; gf = float(all(t in Ts for t in gold)) if gold else np.nan
                bud_acc[f"lhd|{K}"]["r"].append(r); bud_acc[f"lhd|{K}"]["g"].append(gf)
                Tk = topk_sorted[:K]; Tks = set(Tk); hitk = sum(1 for t in gold if t in Tks)
                rk = hitk / len(gold) if gold else np.nan; gfk = float(all(t in Tks for t in gold)) if gold else np.nan
                bud_acc[f"topk|{K}"]["r"].append(rk); bud_acc[f"topk|{K}"]["g"].append(gfk)
                perq[qid][f"lhd|{K}"] = r; perq[qid][f"topk|{K}"] = rk
            if qi % 300 == 0: print(qi, len(qids), flush=True)

    # equivalent budget at the question level: method@50 vs smallest K' whose topk recall reaches it
    eq = []
    for qid, d in perq.items():
        if "lhd|50" not in d or np.isnan(d["lhd|50"]): continue
        target = d["lhd|50"]
        kk = None
        for K in BKS:
            if d[f"topk|{K}"] >= target - 1e-12:
                kk = K; break
        eq.append((50, kk, target))
    reached = [k for _, k, _ in eq if k is not None]
    out = {"tau": {k: {m: float(np.nanmean(v)) for m, v in d.items()} | {"n": len(d["r"])} for k, d in tau_acc.items()},
           "budget": {k: {m: float(np.nanmean(v)) for m, v in d.items()} | {"n": len(d["r"])} for k, d in bud_acc.items()},
           "by_amb": {f"{t}|{K}|{a}": {m: float(np.nanmean(v)) for m, v in d.items()} | {"n": len(d["r"])} for (t, K, a), d in byamb.items()},
           "equiv_budget": dict(n=len(eq), reached=len(reached), mean_topk_K=float(np.mean(reached)) if reached else float("nan"),
                                p50_topk_K=float(np.median(reached)) if reached else float("nan"),
                                frac_topk_never_reaches=float(1 - len(reached) / len(eq)))}
    json.dump(out, open(args.out, "w"), indent=1)
    print("== tau sweep (recall / gold_full)")
    for K in (25, 50, 100):
        print(f"K={K}: " + " ".join(f"t={t}:{out['tau'][f'{t}|{K}']['r']:.3f}/{out['tau'][f'{t}|{K}']['g']:.3f}" for t in TAUS))
    print("== budget")
    for K in BKS:
        print(f"K={K:3d}: lhd={out['budget'][f'lhd|{K}']['r']:.3f}/{out['budget'][f'lhd|{K}']['g']:.3f} topk={out['budget'][f'topk|{K}']['r']:.3f}/{out['budget'][f'topk|{K}']['g']:.3f}")
    print("== best tau by ambiguity (K=50)")
    for a in (1, 2, 3, 4, 5, 6, 7):
        best = max(TAUS, key=lambda t: out["by_amb"].get(f"{t}|50|{a}", {}).get("r", -1))
        if f"{best}|50|{a}" in out["by_amb"]:
            print(f"amb/seed bucket {a}: best tau={best} recall={out['by_amb'][f'{best}|50|{a}']['r']:.3f} n={out['by_amb'][f'{best}|50|{a}']['n']}")
    print("== equivalent budget:", out["equiv_budget"])


if __name__ == "__main__":
    main()
