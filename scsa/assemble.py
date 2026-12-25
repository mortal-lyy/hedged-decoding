"""Subgraph assembly strategies over triple scores + retrieval evaluation on GTSQA.

Strategies (all return an ordered list of triple ids, truncated to budget K):
  topk      : SubgraphRAG top-K
  pcst      : prize-collecting Steiner tree over scores with seeds as terminals (connectivity, no sketch)
  star      : depth-bounded Steiner star with uniform depth bound D (connectivity + generic structure, no sketch)
  scsa      : sketch-constrained Steiner star using predicted per-seed depths (soft fallback to top-K)
  scsa_oracle: same with gold seed depths

python assemble.py --pkl test.pkl --scores scores_test.pkl [--sketch sketch_test.pkl] --ks 25 50 100 200 --out results.json
"""
import argparse, heapq, json, math, pickle, time
from collections import defaultdict
import numpy as np

EPS = 1e-6


def bounded_dijkstra(adj, src, max_depth, n_nodes):
    """adj: list of (nbr, triple_id, cost). Returns best[(node)] = (cost, depth) within <= max_depth hops and parents."""
    INF = float("inf")
    best = {}  # (node, depth) -> cost
    parent = {}
    pq = [(0.0, 0, src)]
    best[(src, 0)] = 0.0
    out_cost = {src: (0.0, 0)}
    while pq:
        c, d, u = heapq.heappop(pq)
        if best.get((u, d), INF) < c:
            continue
        if d == max_depth:
            continue
        for v, tid, w in adj[u]:
            nd, nc = d + 1, c + w
            if nc < best.get((v, nd), INF):
                best[(v, nd)] = nc
                parent[(v, nd)] = (u, d, tid)
                heapq.heappush(pq, (nc, nd, v))
                if nc < out_cost.get(v, (INF, 0))[0]:
                    out_cost[v] = (nc, nd)
    return out_cost, parent


def path_triples(parent, node, depth):
    tr = []
    while depth > 0:
        u, d, tid = parent[(node, depth)]
        tr.append(tid); node, depth = u, d
    return tr


def steiner_star(h, t, scores, seeds, depths, n_nodes, top_m=3, min_cover=None, return_cands=False):
    """Return ordered triple ids: union of best paths from each seed to top-m candidate answer nodes."""
    adj = [[] for _ in range(n_nodes)]
    w = -np.log(scores + EPS)
    for i in range(len(h)):
        adj[h[i]].append((t[i], i, w[i])); adj[t[i]].append((h[i], i, w[i]))
    reach, parents = [], []
    for s, d in zip(seeds, depths):
        oc, par = bounded_dijkstra(adj, s, d, n_nodes)
        reach.append(oc); parents.append(par)
    seed_set = set(seeds)
    cand = defaultdict(lambda: [0.0, 0])
    for oc in reach:
        for v, (c, d) in oc.items():
            if v in seed_set:
                continue
            cand[v][0] += c; cand[v][1] += 1
    if not cand:
        return ([], []) if return_cands else []
    need = min_cover or len(seeds)
    ranked = sorted(cand.items(), key=lambda kv: (-(kv[1][1] >= need), -kv[1][1], kv[1][0]))
    chosen, seen = [], set()
    for v, (c, k) in ranked[:top_m]:
        for oc, par in zip(reach, parents):
            if v in oc:
                for tid in path_triples(par, v, oc[v][1]):
                    if tid not in seen:
                        seen.add(tid); chosen.append(tid)
    if return_cands:
        return chosen, [v for v, _ in ranked[:top_m]]
    return chosen


def top_joint_sketches(probs, k):
    """probs: (n_seeds, MAX_D) -> top-k joint depth assignments (list of (depths, prob)) via beam."""
    beams = [([], 1.0)]
    for row in probs:
        new = []
        for d, p in beams:
            for j in range(len(row)):
                new.append((d + [j + 1], p * float(row[j])))
        beams = sorted(new, key=lambda x: -x[1])[:k]
    return beams


def marginal_assembly(h, t, scores, seeds, probs, n_nodes, top_m, budget, k_sketch=5):
    """Rank triples by marginal inclusion mass: sum over top-k joint sketches z of P(z) * sum over top-m candidate
    answers a (weight ~ softmax of -path cost) of 1[triple on path(z,a)]."""
    combos = top_joint_sketches(probs, k_sketch)
    mass = defaultdict(float)
    for depths, pz in combos:
        adj = None
        sel, cands = steiner_star(h, t, scores, seeds, depths, n_nodes, top_m, return_cands=True)
        # recompute per-candidate path sets with weights
        adj = [[] for _ in range(n_nodes)]
        w = -np.log(scores + EPS)
        for i in range(len(h)):
            adj[h[i]].append((t[i], i, w[i])); adj[t[i]].append((h[i], i, w[i]))
        reach, parents = [], []
        for s_, d in zip(seeds, depths):
            oc, par = bounded_dijkstra(adj, s_, d, n_nodes); reach.append(oc); parents.append(par)
        costs = []
        for v in cands:
            c = sum(oc[v][0] for oc in reach if v in oc); costs.append(c)
        if not cands:
            continue
        costs = np.array(costs); wa = np.exp(-(costs - costs.min())); wa = wa / wa.sum()
        for v, pa in zip(cands, wa):
            for oc, par in zip(reach, parents):
                if v in oc:
                    for tid in path_triples(par, v, oc[v][1]):
                        mass[tid] += pz * pa
    order = sorted(mass.items(), key=lambda kv: -kv[1])
    return [tid for tid, _ in order[:budget]]


def expected_coverage_assembly(h, t, scores, seeds, probs, n_nodes, top_m, budget, k_sketch=5, tau=1.0, concave=False):
    """Expected-Coverage Decoding (ECD): enumerate hypotheses (structure z, answer a) with weights
    w = P(z) * softmax(-cost(a|z)/tau); greedily pick triples maximizing sum_h w_h * |S ∩ T_h| / |T_h| (submodular)."""
    combos = top_joint_sketches(probs, k_sketch)
    adj = [[] for _ in range(n_nodes)]
    w = -np.log(scores + EPS)
    for i in range(len(h)):
        adj[h[i]].append((t[i], i, w[i])); adj[t[i]].append((h[i], i, w[i]))
    hyps = []  # (weight, set of triple ids)
    seed_set = set(seeds)
    for depths, pz in combos:
        reach, parents = [], []
        for s_, d in zip(seeds, depths):
            oc, par = bounded_dijkstra(adj, s_, d, n_nodes); reach.append(oc); parents.append(par)
        cand = defaultdict(lambda: [0.0, 0])
        for oc in reach:
            for v, (c, d) in oc.items():
                if v not in seed_set:
                    cand[v][0] += c; cand[v][1] += 1
        if not cand:
            continue
        need = len(seeds)
        ranked = sorted(cand.items(), key=lambda kv: (-(kv[1][1] >= need), -kv[1][1], kv[1][0]))[:top_m]
        costs = np.array([c for _, (c, _) in ranked]); wa = np.exp(-(costs - costs.min()) / tau); wa /= wa.sum()
        for (v, _), pa in zip(ranked, wa):
            tr = set()
            for oc, par in zip(reach, parents):
                if v in oc:
                    tr.update(path_triples(par, v, oc[v][1]))
            if tr:
                hyps.append((pz * float(pa), tr))
    if not hyps:
        return []
    if concave:
        # true submodular greedy with concave per-hypothesis utility f(c)=1-(1-c)^2: saturating coverage makes the
        # selection concentrate on few hypotheses at small budgets and diversify at large budgets.
        f = lambda c: 1.0 - (1.0 - c) ** 2
        cov = [0.0] * len(hyps)
        tid2h = defaultdict(list)
        for hi, (wt, tr) in enumerate(hyps):
            for tid in tr:
                tid2h[tid].append(hi)
        chosen, remaining = [], set(tid2h.keys())
        while remaining and len(chosen) < budget:
            best, best_g = None, -1.0
            for tid in remaining:
                g = 0.0
                for hi in tid2h[tid]:
                    wt, tr = hyps[hi]; c = cov[hi]; step = 1.0 / len(tr)
                    g += wt * (f(min(c + step, 1.0)) - f(c))
                if g > best_g:
                    best, best_g = tid, g
            chosen.append(best); remaining.discard(best)
            for hi in tid2h[best]:
                cov[hi] = min(cov[hi] + 1.0 / len(hyps[hi][1]), 1.0)
        return chosen
    gain = defaultdict(float)
    for wt, tr in hyps:
        for tid in tr:
            gain[tid] += wt / len(tr)
    chosen, seen = [], set()
    covered = [0] * len(hyps)
    tid2h = defaultdict(list)
    for hi, (wt, tr) in enumerate(hyps):
        for tid in tr:
            tid2h[tid].append(hi)
    # lazy greedy: expected-recall gain is additive here (each triple adds wt/|T_h| for each h containing it), so a
    # single sort is exact; diversity emerges because weights are normalized per hypothesis.
    for tid, _ in sorted(gain.items(), key=lambda kv: -kv[1]):
        chosen.append(tid)
        if len(chosen) >= budget:
            break
    return chosen


def mixture_assembly(h, t, scores, seeds, probs, n_nodes, top_m, budget, k_sketch=3):
    """Structure-marginalized decoding: union of assemblies under the top-k joint sketches, ordered by posterior mass."""
    combos = top_joint_sketches(probs, k_sketch)
    out, seen = [], set()
    for depths, p in combos:
        sel = steiner_star(h, t, scores, seeds, depths, n_nodes, top_m)
        for tid in sel:
            if tid not in seen:
                seen.add(tid); out.append(tid)
        if len(out) >= budget:
            break
    return out


def nodepath_assembly(h, t, scores, seeds, n_nodes, top_m, budget):
    """GNN-RAG mechanism with our triple scorer as the node scorer: node score = sum of incident triple scores
    (excluding seeds); take top-m nodes as answer candidates; retrieve union of unweighted shortest paths seed->candidate."""
    node_score = np.zeros(n_nodes); np.add.at(node_score, h, scores); np.add.at(node_score, t, scores)
    seed_set = set(seeds); node_score[list(seed_set)] = -1
    cands = [int(v) for v in np.argsort(-node_score)[:top_m]]
    adj = defaultdict(list)
    for i in range(len(h)):
        adj[h[i]].append((t[i], i)); adj[t[i]].append((h[i], i))
    out, seen = [], set()
    for a in cands:
        for s_ in seeds:
            # BFS shortest path (first found) s_ -> a
            prev = {s_: None}; dq = [s_]; qi = 0; found = False
            while qi < len(dq) and not found:
                u = dq[qi]; qi += 1
                for v, tid in adj[u]:
                    if v not in prev:
                        prev[v] = (u, tid); dq.append(v)
                        if v == a:
                            found = True; break
            if not found:
                continue
            x = a
            while prev[x] is not None:
                u, tid = prev[x]
                if tid not in seen:
                    seen.add(tid); out.append(int(tid))
                x = u
    return out[:budget]


def prim_connected(h, t, scores, seeds, n_nodes, budget):
    """Greedy connected expansion (Prim-like) from all seeds: repeatedly add the highest-scored triple touching
    the current node set, until budget. Connectivity baseline without any structure prior."""
    adj = [[] for _ in range(n_nodes)]
    for i in range(len(h)):
        adj[h[i]].append((t[i], i)); adj[t[i]].append((h[i], i))
    inset = set(seeds); used = set(); pq = []
    for s in seeds:
        for v, tid in adj[s]:
            heapq.heappush(pq, (-float(scores[tid]), tid, v))
    out = []
    while pq and len(out) < budget:
        negs, tid, v = heapq.heappop(pq)
        if tid in used:
            continue
        used.add(tid); out.append(tid)
        if v not in inset:
            inset.add(v)
            for u, tid2 in adj[v]:
                if tid2 not in used:
                    heapq.heappush(pq, (-float(scores[tid2]), tid2, u))
    return out


def fill(order_core, scores, k):
    out = list(order_core[:k])
    if len(out) < k:
        seen = set(out)
        for i in np.argsort(-scores):
            if len(out) >= k:
                break
            if int(i) not in seen:
                out.append(int(i)); seen.add(int(i))
    return out


def evaluate(rec, sel, k):
    gold = rec["gold_mask"]; ng = int(gold.sum())
    sel = sel[:k]
    hit = int(gold[sel].sum()) if sel else 0
    rec_ = hit / ng if ng else None
    prec = hit / len(sel) if sel else 0.0
    f1 = 2 * prec * rec_ / (prec + rec_) if rec_ and (prec + rec_) > 0 else 0.0
    nodes = set(rec["h"][sel].tolist()) | set(rec["t"][sel].tolist())
    ans = rec["answer_ids"]
    ans_rec = (sum(1 for a in ans if a in nodes) / len(ans)) if ans else None
    return dict(recall=rec_, precision=prec, f1=f1, ans_recall=ans_rec, n=len(sel))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--scores", required=True)
    ap.add_argument("--sketch", default=None); ap.add_argument("--ks", nargs="+", type=int, default=[25, 50, 100, 200])
    ap.add_argument("--out", required=True); ap.add_argument("--save-sel", default=None)
    ap.add_argument("--uniform-depth", type=int, default=3); ap.add_argument("--top-m", type=int, default=3)
    ap.add_argument("--conf-th", type=float, default=0.0)
    ap.add_argument("--depth-quantile", type=float, default=0.0, help="use smallest depth with cumulative prob >= q instead of argmax")
    ap.add_argument("--strategies", nargs="+", default=["topk", "prim", "star", "scsa", "scsa_oracle"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--k-sketch", type=int, default=3)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--include-nogold", action="store_true", help="also produce selections for questions without gold triples (for full-test-set reader runs)")
    args = ap.parse_args()
    ans_in_cand = []
    recs = pickle.load(open(args.pkl, "rb"))
    if args.limit:
        recs = recs[: args.limit]
    scores = pickle.load(open(args.scores, "rb"))
    sketch = pickle.load(open(args.sketch, "rb")) if args.sketch else {}
    agg = defaultdict(lambda: defaultdict(list))  # (strategy,k,test_type) -> metric -> list
    selections = {}
    t0 = time.time()
    for qi, rec in enumerate(recs):
        s = scores.get(rec["id"])
        if s is None or len(s) == 0 or (rec["gold_mask"].sum() == 0 and not args.include_nogold) or not rec["seed_ids"]:
            continue
        h, t, n = rec["h"], rec["t"], len(rec["ent_labels"])
        seeds = rec["seed_ids"]
        gold_d = rec["sketch"]["seed_depths"]
        pred = sketch.get(rec["id"])
        orders = {}
        if "topk" in args.strategies:
            orders["topk"] = [int(i) for i in np.argsort(-s)]
        if "prim" in args.strategies:
            orders["prim"] = prim_connected(h, t, s, seeds, n, max(args.ks))
        if "nodepath" in args.strategies:
            orders["nodepath"] = nodepath_assembly(h, t, s, seeds, n, args.top_m, max(args.ks))
        if "star" in args.strategies:
            orders["star"] = steiner_star(h, t, s, seeds, [args.uniform_depth] * len(seeds), n, args.top_m)
        if "scsa_oracle" in args.strategies:
            d = [x if x >= 1 else args.uniform_depth for x in gold_d]
            orders["scsa_oracle"], cands = steiner_star(h, t, s, seeds, d, n, args.top_m, return_cands=True)
            ans_in_cand.append(float(any(a in cands for a in rec["answer_ids"])))
        if "scsa_mix" in args.strategies and pred is not None and pred["seed_depths"] and "probs" in pred:
            orders["scsa_mix"] = mixture_assembly(h, t, s, seeds, pred["probs"], n, args.top_m, max(args.ks), args.k_sketch)
        if "scsa_marg" in args.strategies and pred is not None and pred["seed_depths"] and "probs" in pred:
            orders["scsa_marg"] = marginal_assembly(h, t, s, seeds, pred["probs"], n, args.top_m, max(args.ks), args.k_sketch)
        if "scsa_prior" in args.strategies:
            prior = np.array([[0.74, 0.22, 0.035, 0.004, 0.001]] * len(seeds))
            orders["scsa_prior"] = mixture_assembly(h, t, s, seeds, prior, n, args.top_m, max(args.ks), args.k_sketch)
        if "ecd" in args.strategies:
            prior = np.array([[0.74, 0.22, 0.035, 0.004, 0.001]] * len(seeds))
            orders["ecd"] = expected_coverage_assembly(h, t, s, seeds, prior, n, args.top_m, max(args.ks), args.k_sketch, args.tau)
        if "ecd_concave" in args.strategies:
            prior = np.array([[0.74, 0.22, 0.035, 0.004, 0.001]] * len(seeds))
            orders["ecd_concave"] = expected_coverage_assembly(h, t, s, seeds, prior, n, args.top_m, max(args.ks), args.k_sketch, args.tau, concave=True)
        if "scsa_uniform" in args.strategies:
            uni = np.array([[0.34, 0.33, 0.33, 0.0, 0.0]] * len(seeds))
            orders["scsa_uniform"] = mixture_assembly(h, t, s, seeds, uni, n, args.top_m, max(args.ks), args.k_sketch)
        if "scsa" in args.strategies and pred is not None and pred["seed_depths"]:
            if args.depth_quantile > 0 and "probs" in pred:
                cum = np.cumsum(pred["probs"], axis=1)
                d = [int(np.searchsorted(cum[i], args.depth_quantile) + 1) for i in range(len(pred["seed_depths"]))]
                d = [min(max(x, 1), cum.shape[1]) for x in d]
            else:
                d = [dd if c >= args.conf_th else args.uniform_depth for dd, c in zip(pred["seed_depths"], pred["conf"])]
            orders["scsa"] = steiner_star(h, t, s, seeds, d, n, args.top_m)
        tts = rec["test_type"] or ["all"]
        selections[rec["id"]] = {}
        for name, order in orders.items():
            for k in args.ks:
                sel = fill(order, s, k)
                if name in ("topk",):
                    sel = order[:k]
                m = evaluate(rec, sel, k)
                for tt in list(tts) + ["ALL"]:
                    for mk, mv in m.items():
                        if mv is not None:
                            agg[(name, k, tt)][mk].append(mv)
                selections[rec["id"]][(name, k)] = sel
        if qi % 200 == 0:
            print(f"{qi}/{len(recs)} {time.time()-t0:.0f}s", flush=True)
    table = {}
    for (name, k, tt), md in agg.items():
        table[f"{name}|{k}|{tt}"] = {mk: round(float(np.mean(v)), 4) for mk, v in md.items()} | {"count": len(md["precision"])}
    json.dump(table, open(args.out, "w"), indent=1)
    if ans_in_cand:
        print(f"oracle-sketch: answer among top-{args.top_m} candidate nodes in {np.mean(ans_in_cand):.3f} of questions")
    if args.save_sel:
        pickle.dump(selections, open(args.save_sel, "wb"), protocol=4)
    # print summary
    for tt in ["ALL", "in_distribution", "unseen_relation_type", "unseen_graph_type"]:
        print(f"== {tt}")
        for k in args.ks:
            for name in args.strategies:
                key = f"{name}|{k}|{tt}"
                if key in table:
                    r = table[key]
                    print(f"{name:12s} K={k:4d} recall {r['recall']:.3f} prec {r['precision']:.3f} f1 {r['f1']:.3f} ansR {r.get('ans_recall', float('nan')):.3f} n={r['count']}")


if __name__ == "__main__":
    main()
