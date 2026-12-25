# -*- coding: utf-8 -*-
"""A3: is the linear relaxation good? Same hypothesis superset and weights, three selectors:
  linear   = exact solution for F (sort by marginal inclusion mass)   [current method]
  submod   = greedy for the true objective G(T) = sum_h w_h 1[Pi_h subset T] (monotone submodular)
  topk     = SubgraphRAG top-K (upper-bound reference for the same budget)
Metrics: gold complete-chain rate, evidence recall, G(T), F(T).

python p2_submodular.py [--limit 400]
"""
import argparse, heapq, json, pickle
from collections import defaultdict
import numpy as np
import torch
from assemble import fill
from lhd_train import LHD, include_mask

KS = (25, 50, 100)


def weights_of(q, model, mu, sd, qmu, qsd, eps):
    hy = q["hyps"]
    X = torch.from_numpy(np.stack([h["feats"] for h in hy]))
    qf = torch.from_numpy(q["qfeats"])
    w, _, _ = model((X - mu) / sd, (qf - qmu) / qsd, X)
    m = include_mask(w, eps).numpy()
    wn = w.numpy() * m
    if wn.sum() <= 0:
        wn = w.numpy()
    return wn / wn.sum()


def linear_order(hy, w):
    gain = defaultdict(float)
    for hi, h in enumerate(hy):
        for t in h["tids"]:
            gain[t] += w[hi] / len(h["tids"])
    return [int(t) for t, _ in sorted(gain.items(), key=lambda kv: -kv[1])]


def submod_order(hy, w, K):
    """greedy on G(T)=sum_h w_h 1[Pi_h subset T]; marginal gain of a triple is the mass of hypotheses it completes."""
    sets = [set(h["tids"]) for h in hy]
    tid2h = defaultdict(list)
    for hi, st in enumerate(sets):
        for t in st:
            tid2h[t].append(hi)
    cov = [0] * len(sets)
    gain = defaultdict(float)
    for hi, st in enumerate(sets):
        if len(st) == 1:
            gain[next(iter(st))] += w[hi]
    chosen, seen = [], set()
    heap = [(-g, t) for t, g in gain.items()]
    heapq.heapify(heap)
    while heap and len(chosen) < K:
        ng, t = heapq.heappop(heap)
        if t in seen or -ng < gain.get(t, 0.0) - 1e-12:
            continue  # stale entry
        seen.add(t); chosen.append(int(t))
        for hi in tid2h[t]:
            cov[hi] += 1
            if cov[hi] == len(sets[hi]) - 1:
                for u in sets[hi]:
                    if u not in seen:
                        gain[u] += w[hi]
                        heapq.heappush(heap, (-gain[u], u))
    return chosen


def F_of(T, hy, w):
    Ts = set(int(x) for x in T)
    return sum(w[hi] * (sum(1 for t in h["tids"] if t in Ts) / len(h["tids"])) for hi, h in enumerate(hy))


def G_of(T, hy, w):
    Ts = set(int(x) for x in T)
    return sum(w[hi] for hi, h in enumerate(hy) if all(t in Ts for t in h["tids"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default=r"D:\scsa_work\runs\lhd\featsU_test_s42.pkl")
    ap.add_argument("--scores", default=r"D:\scsa_work\runs\scores_full_gte_test_s42.pkl")
    ap.add_argument("--ckpt", default=r"D:\scsa_work\runs\lhd\lhdU_s42.pt")
    ap.add_argument("--out", default=r"D:\scsa_work\runs\ext\p2_submodular_s42.json")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    feats = pickle.load(open(args.feats, "rb")); scores = pickle.load(open(args.scores, "rb"))
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = LHD(len(ck["mu"]), len(ck["qmu"]), ck["hid"], ck["use_temp"], ck.get("structured", False))
    model.load_state_dict(ck["state"]); model.eval()
    mu, sd, qmu, qsd = [torch.from_numpy(ck[k]) for k in ("mu", "sd", "qmu", "qsd")]
    eps = ck.get("eps", 0.01)
    qids = [q for q in feats if q in scores and feats[q]["hyps"]]
    if args.limit:
        qids = qids[: args.limit]
    acc = defaultdict(lambda: defaultdict(list))
    with torch.no_grad():
        for qi, qid in enumerate(qids):
            q = feats[qid]; hy = q["hyps"]; s = scores[qid]; gold = set(q["gold"])
            w = weights_of(q, model, mu, sd, qmu, qsd, eps)
            lo = linear_order(hy, w)
            for K in KS:
                sel_l = fill(lo, s, K)
                sel_s = fill(submod_order(hy, w, K), s, K)
                sel_t = [int(i) for i in np.argsort(-s)[:K]]
                for name, T in (("linear", sel_l), ("submod", sel_s), ("topk", sel_t)):
                    hit = sum(1 for t in gold if t in set(T))
                    r = hit / len(gold) if gold else np.nan
                    gf = float(all(t in set(T) for t in gold)) if gold else np.nan
                    for tt in list(q.get("test_type") or []) + ["ALL"]:
                        a = acc[(name, K, tt)]
                        a["recall"].append(r); a["gold_full"].append(gf); a["G"].append(G_of(T, hy, w)); a["F"].append(F_of(T, hy, w))
            if qi % 200 == 0:
                print(qi, len(qids), flush=True)
    out = {"by_split": {}, "n": len(qids)}
    for (name, K, tt), a in acc.items():
        out["by_split"][f"{name}|{K}|{tt}"] = {k: float(np.nanmean(v)) for k, v in a.items()} | {"n": len(a["recall"])}
    json.dump(out, open(args.out, "w"), indent=1)
    for K in KS:
        for tt in ("ALL", "in_distribution", "unseen_relation_type", "unseen_graph_type"):
            line = f"K={K:3d} {tt:20s} "
            for name in ("linear", "submod", "topk"):
                k = f"{name}|{K}|{tt}"
                if k in out["by_split"]:
                    r = out["by_split"][k]
                    line += f"{name}: rec={r['recall']:.3f} gold={r['gold_full']:.3f} G={r['G']:.3f} F={r['F']:.3f} | "
            print(line)


if __name__ == "__main__":
    main()
