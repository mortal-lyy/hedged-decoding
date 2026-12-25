import heapq
from collections import defaultdict
import numpy as np
from assemble import EPS, bounded_dijkstra, fill, path_triples
from lhd_build import hyps_union
from lhd_oracle import structures, hyps_for
from lhd_train import fixed_order
from vhd import Hyps


def all_depths(adj, source, depth):
    best = {(source, 0): 0.0}
    parent = {}
    levels = [{source: (0.0, 0)} for limit in range(depth + 1)]
    queue = [(0.0, 0, source)]
    while queue:
        cost, level, node = heapq.heappop(queue)
        if best[node, level] < cost or level == depth:
            continue
        next_level = level + 1
        for neighbor, edge, weight in adj[node]:
            new = cost + weight
            state = neighbor, next_level
            if new >= best.get(state, float('inf')):
                continue
            best[state] = new
            parent[state] = (node, level, edge)
            if next_level < depth:
                heapq.heappush(queue, (new, next_level, neighbor))
            for limit in range(next_level, depth + 1):
                if new < levels[limit].get(neighbor, (float('inf'), 0))[0]:
                    levels[limit][neighbor] = (new, next_level)
    return levels, parent


class Search:
    chain = Hyps.chain

    def __init__(self, record, scores, role, version, uniform=False, graph=None):
        self.seeds = record['seed_ids']
        self.seed_set = set(self.seeds)
        self.D = 3
        self.n = len(record['ent_labels'])
        head, tail = record['h'], record['t']
        weights = -np.log(scores + EPS)
        if version == 4:
            import csr_search
            if graph is None:
                graph = csr_search.adjacency(head,tail,self.n)
        else:
            adj = [[] for node in range(self.n)]
            for edge, weight in enumerate(weights):
                start, end = head[edge], tail[edge]
                adj[start].append((end, edge, weight))
                adj[end].append((start, edge, weight))
        self.par, self.reach = {}, {}
        for seed in self.seeds:
            if version == 4:
                levels, parents = csr_search.all_depths(graph,weights,seed,uniform or role=='rank')
                for depth, reached in levels.items():
                    self.reach[seed,depth] = reached
                    self.par[seed,depth] = parents
            elif version >= 3 and not uniform and role != 'rank':
                levels, parents = all_depths(adj, seed, self.D)
                for depth in (1, 2, 3):
                    self.reach[seed, depth] = levels[depth]
                    self.par[seed, depth] = parents
            else:
                for depth in ((3,) if uniform or role == 'rank' else (1, 2, 3)):
                    self.reach[seed, depth], self.par[seed, depth] = bounded_dijkstra(adj, seed, depth, self.n)
        if role == 'fixed':
            return
        info = defaultdict(lambda: {'cost': 0.0, 'cov': 0})
        for seed in self.seeds:
            for node, (cost, depth) in self.reach[seed, self.D].items():
                if node not in self.seed_set:
                    info[node]['cost'] += cost
                    info[node]['cov'] += 1
        self.info = info
        self.ranked = sorted(info, key=lambda node: (-info[node]['cov'], info[node]['cost']))
        if role == 'rank':
            return
        self.sig, self.groups = {}, defaultdict(list)
        for node in self.ranked:
            signature = []
            for seed in self.seeds:
                reach = self.reach[seed, self.D]
                if node not in reach:
                    signature.append(None)
                    continue
                parts, cursor = [], seed
                for edge in reversed(path_triples(self.par[seed, self.D], node, reach[node][1])):
                    forward = head[edge] == cursor
                    parts.append((int(record['r'][edge]), forward))
                    cursor = tail[edge] if forward else head[edge]
                signature.append(tuple(parts))
            self.sig[node] = tuple(signature)
            self.groups[tuple(signature)].append(node)


def fixed(record, scores, config, budget, version=3):
    if not len(scores) or not record['seed_ids']:
        return fill([], scores, budget)
    count, limit, temperature = config.split('|')
    uniform = count == 'u3'
    search = Search(record, scores, 'fixed', version, uniform)
    hypotheses = []
    for index, (depths, prior) in enumerate(structures(len(search.seeds), k=5)):
        is_uniform = all(depth == 3 for depth in depths)
        if not (is_uniform if uniform else index < int(count)):
            continue
        for position, (node, cost, edges) in enumerate(hyps_for(search, depths, int(limit))):
            vector = np.array([np.log(prior+1e-9),0,is_uniform,cost,0,0,position/20], dtype=np.float32)
            hypotheses.append(dict(z=index, feats=vector, tids=edges))
    return fill(fixed_order(dict(hyps=hypotheses), config), scores, budget)


def learned_features(rec, s, rank_scores, version=3):
    m = 20
    graph = None
    if version == 4:
        from csr_search import adjacency
        graph = adjacency(rec['h'],rec['t'],len(rec['ent_labels']))
    H = Hyps(rec, s, D=3) if version == 1 else Search(rec, s, 'base', version,graph=graph)
    n_seed = len(H.seeds)
    deg = np.bincount(np.concatenate([rec['h'],rec['t']]), minlength=len(rec['ent_labels']))
    Z = structures(n_seed, k=5)
    Hr = Hyps(rec, rank_scores, D=3) if version == 1 else Search(rec, rank_scores, 'rank', version,graph=graph)
    extra = Hr.ranked[:m]
    per_z, rank_in_z = {}, {}
    for depths, prior in Z:
        candidates = hyps_union(H, depths, m, extra)
        per_z[depths] = [(node,cost,edges) for node,cost,edges,position in candidates]
        rank_in_z[depths] = {node:position for node,cost,edges,position in candidates}
    all_costs = [c for v in per_z.values() for (_, c, _) in v]
    gmin = min(all_costs) if all_costs else 0.0
    appear = defaultdict(int)
    for v in per_z.values():
        for a, _, _ in v: appear[a] += 1
    # leaders: 3 globally cheapest hypotheses' triples
    leaders = sorted([(c, tr) for v in per_z.values() for (_, c, tr) in v], key=lambda x: x[0])[:3]
    lead_set = set(t for _, tr in leaders for t in tr)
    n_cands = len(H.ranked)
    # ranker posterior features
    rk = None
    if Hr is not None:
        top_r = Hr.ranked[:20]
        cr = np.array([Hr.info[v]["cost"] for v in top_r]) if top_r else np.zeros(1)
        pr = np.exp(-(cr - cr.min())); pr /= pr.sum()
        rk = dict(order={v: i for i, v in enumerate(Hr.ranked)}, info=Hr.info, cmin=float(cr.min()) if top_r else 0.0,
                  prob={v: float(p) for v, p in zip(top_r, pr)}, ent=float(-(pr * np.log(pr + 1e-12)).sum()),
                  agree=float(bool(top_r) and bool(H.ranked) and top_r[0] == H.ranked[0]))
    hyps = []
    for zi, (z, pz) in enumerate(Z):
        hy = per_z[z]
        if not hy: continue
        zmin = min(c for _, c, _ in hy)
        sets = [set(tr) for _, _, tr in hy]
        for rank, (a, c, tr) in enumerate(hy):
            rpos = rank_in_z[z][a] if rank_in_z is not None else rank
            st = sets[rank]
            others = [len(st & o) / len(st | o) for j, o in enumerate(sets) if j != rank]
            cov = sum(1 for j, sd in enumerate(H.seeds) if a in H.reach[(sd, z[j])])
            dused = np.mean([H.reach[(sd, z[j])][a][1] / z[j] for j, sd in enumerate(H.seeds) if a in H.reach[(sd, z[j])]])
            sc = s[np.array(tr)]
            grp = H.groups.get(H.sig.get(a), [])
            f = [np.log(pz + 1e-9), float(np.mean(z)), float(z == tuple([3] * n_seed)), c, c - zmin, c - gmin, min(rpos, 3 * m) / m, cov / n_seed, len(tr), len(tr) / max(1, sum(z)),
                 np.log1p(deg[a]), appear[a] / len(Z), float(sc.mean()), float(sc.min()), float(sc.max()), len(st & lead_set) / len(st),
                 float(np.mean(others)) if others else 0.0, len(grp) / max(1, n_cands), float(dused)]
            if rk is not None:
                r_ = rk["order"].get(a, 999)
                f += [np.log1p(r_), float(r_ < 10), float(r_ < 20), (rk["info"][a]["cost"] - rk["cmin"]) if a in rk["info"] else 20.0, rk["prob"].get(a, 0.0)]
            hyps.append(dict(z=zi, a=int(a), tids=[int(t) for t in tr], feats=np.array(f, dtype=np.float32), label=0))
    # question-level
    top = H.ranked[:20]
    costs = np.array([H.info[v]["cost"] for v in top]) if top else np.zeros(1)
    p = np.exp(-(costs - costs.min())); p /= p.sum(); ent = float(-(p * np.log(p + 1e-12)).sum())
    gap2 = float(costs[1] - costs[0]) if len(costs) > 1 else 0.0
    best_per_z = {z: per_z[z][0][0] for z, _ in Z if per_z[z]}
    amb = len(set(best_per_z.values()))
    nsig = len({H.sig[v] for v in top if v in H.sig})
    qf = np.array([n_seed, np.log1p(len(rec["h"])), np.log1p(n_cands), amb, ent, gap2, nsig, len(hyps)] + ([rk["ent"], rk["agree"]] if rk is not None else []), dtype=np.float32)
    return dict(hyps=hyps, qfeats=qf, gold=[], n_gold=0)
