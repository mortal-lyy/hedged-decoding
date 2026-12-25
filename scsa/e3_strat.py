"""E3: depth-stratified hedging for single-seed questions. The current decoder ranks candidates by accumulated path
cost, so with one seed deep candidates never enter the budget. 'strat' allocates a per-depth candidate quota
(m candidates at each depth 1..Dmax, lowest-cost first), unions their paths, then fills with the ECD order and top-K.
Multi-seed questions use ECD unchanged, so differences are confined to single-seed classes.

python e3_strat.py --pkl test.pkl --scores scores.pkl --ks 25 50 100 --m 3 --dmax 3 --out e3.json
"""
import argparse, json, pickle
from collections import defaultdict
import numpy as np
from assemble import bounded_dijkstra, path_triples, steiner_star, expected_coverage_assembly, fill, evaluate, EPS
from structure_breakdown import struct_class

PRIOR = [0.74, 0.22, 0.035, 0.004, 0.001]


def stratified_single(h, t, s, seed, n, m, dmax, weights=None):
    adj = [[] for _ in range(n)]; w = -np.log(s + EPS)
    for i in range(len(h)):
        adj[h[i]].append((t[i], i, w[i])); adj[t[i]].append((h[i], i, w[i]))
    oc, par = bounded_dijkstra(adj, seed, dmax, n)
    by_depth = defaultdict(list)
    for v, (c, d) in oc.items():
        if v != seed and d >= 1:
            by_depth[d].append((c, v))
    hyps = []
    for d in range(1, dmax + 1):
        cands = sorted(by_depth[d])[:m]
        if not cands:
            continue
        costs = np.array([c for c, _ in cands]); wa = np.exp(-(costs - costs.min())); wa /= wa.sum()
        pd = weights[d - 1] if weights is not None else 1.0 / dmax
        for (c, v), pa in zip(cands, wa):
            hyps.append((pd * pa, set(path_triples(par, v, d))))
    gain = defaultdict(float)
    for wt, tr in hyps:
        for tid in tr:
            gain[tid] += wt / len(tr)
    return [tid for tid, _ in sorted(gain.items(), key=lambda kv: -kv[1])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--scores", required=True); ap.add_argument("--ks", nargs="+", type=int, default=[25, 50, 100])
    ap.add_argument("--m", type=int, default=3); ap.add_argument("--dmax", type=int, default=3); ap.add_argument("--out", required=True); ap.add_argument("--save-sel", default=None)
    args = ap.parse_args()
    recs = pickle.load(open(args.pkl, "rb")); scores = pickle.load(open(args.scores, "rb"))
    per = defaultdict(lambda: defaultdict(list)); perq = defaultdict(dict); cls = {}; sels = {}
    for qi, rec in enumerate(recs):
        s = scores.get(rec["id"])
        if s is None or len(s) == 0 or rec["gold_mask"].sum() == 0 or not rec["seed_ids"]:
            continue
        h, t, n, seeds = rec["h"], rec["t"], len(rec["ent_labels"]), rec["seed_ids"]; K = max(args.ks)
        prior = np.array([PRIOR] * len(seeds)); ecd = expected_coverage_assembly(h, t, s, seeds, prior, n, 20, K, 5)
        orders = {"topk": [int(i) for i in np.argsort(-s)], "star": steiner_star(h, t, s, seeds, [2] * len(seeds), n, 3), "ecd": ecd}
        if len(seeds) == 1:
            core = stratified_single(h, t, s, seeds[0], n, args.m, args.dmax)
            core_p = stratified_single(h, t, s, seeds[0], n, args.m, args.dmax, weights=PRIOR[: args.dmax])
            seen = set(core); orders["strat"] = core + [x for x in ecd if x not in seen]
            seen = set(core_p); orders["strat_prior"] = core_p + [x for x in ecd if x not in seen]
        else:
            orders["strat"] = ecd; orders["strat_prior"] = ecd
        cls[rec["id"]] = struct_class(rec); sels[rec["id"]] = {}
        for name, order in orders.items():
            for K in args.ks:
                sel = order[:K] if name == "topk" else fill(order, s, K); mt = evaluate(rec, sel, K)
                perq[rec["id"]][(name, K)] = mt["recall"]; sels[rec["id"]][(name, K)] = sel
                per[(name, K, cls[rec["id"]])]["recall"].append(mt["recall"]); per[(name, K, cls[rec["id"]])]["ans"].append(mt["ans_recall"] or 0.0)
                per[(name, K, "ALL")]["recall"].append(mt["recall"]); per[(name, K, "ALL")]["ans"].append(mt["ans_recall"] or 0.0)
        if qi % 300 == 0:
            print(qi, flush=True)
    names = ["topk", "star", "ecd", "strat", "strat_prior"]; classes = sorted({c for _, _, c in per if c != "ALL"}) + ["ALL"]; out = {}
    rng = np.random.default_rng(0)
    for K in args.ks:
        print(f"\n===== K={K}: recall/ansR per structure class =====")
        print(f"{'class':16s} {'n':>5s} " + " ".join(f"{nm:>15s}" for nm in names))
        for c in classes:
            print(f"{c:16s} {len(per[('topk', K, c)]['recall']):5d} " + " ".join(f"{np.mean(per[(nm, K, c)]['recall']):7.3f}/{np.mean(per[(nm, K, c)]['ans']):6.3f}" for nm in names))
            out[f"{K}|{c}"] = {nm: dict(recall=float(np.mean(per[(nm, K, c)]["recall"])), ans=float(np.mean(per[(nm, K, c)]["ans"]))) for nm in names}
        for c in classes:
            ids = [q for q in perq if (c == "ALL" or cls[q] == c)]
            if len(ids) < 20:
                continue
            for a, b_ in (("strat", "ecd"), ("strat", "star"), ("strat_prior", "ecd")):
                d = np.array([perq[i][(a, K)] - perq[i][(b_, K)] for i in ids]); bb = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
                sig = "*" if (np.percentile(bb, 2.5) > 0 or np.percentile(bb, 97.5) < 0) else " "
                print(f"  {a}-{b_} K={K} {c:16s} n={len(ids):5d} {d.mean():+.4f} [{np.percentile(bb,2.5):+.4f},{np.percentile(bb,97.5):+.4f}]{sig}")
    json.dump(out, open(args.out, "w"), indent=1)
    if args.save_sel:
        pickle.dump(sels, open(args.save_sel, "wb"), protocol=4)


if __name__ == "__main__":
    main()
