"""E7 substitute for G-Retriever: official prize/cost construction (copied from baseline_gretriever.pcst_select_edges,
itself verbatim from G-Retriever's retrieval_via_pcst), with the PCST solver replaced by networkx's Steiner-tree
approximation (pcst_fast returns degenerate output on this machine and cannot be rebuilt without MSVC).
Terminals = top-k prized nodes + endpoints of edges whose prize exceeds cost (the official code attaches those as
zero-cost virtual nodes). Edge weight = cost_e - prize_e (clipped at 1e-3). Terminals outside the component of the
best-prized node are dropped (PCST would likewise leave them unconnected).

python baseline_gretriever_nx.py --pkl test.pkl --emb-dir EMB --scores scores.pkl --out sel_gret_nx.pkl --topk 3 --topk-e 3 --cost-e 0.5
"""
import argparse, pickle, time
from collections import defaultdict
import numpy as np
import torch
import networkx as nx
from networkx.algorithms.approximation import steiner_tree
from retriever import EmbCache
from assemble import evaluate


def prizes_official(x, edge_attr, q_emb, topk, topk_e, cost_e):
    c = 0.01; num_nodes = x.size(0)
    n_prizes = torch.nn.CosineSimilarity(dim=-1)(q_emb, x)
    topk = min(topk, num_nodes); _, idx = torch.topk(n_prizes, topk, largest=True)
    n_prizes = torch.zeros_like(n_prizes); n_prizes[idx] = torch.arange(topk, 0, -1).float()
    e_prizes = torch.nn.CosineSimilarity(dim=-1)(q_emb, edge_attr)
    topk_e = min(topk_e, e_prizes.unique().size(0)); topk_e_values, _ = torch.topk(e_prizes.unique(), topk_e, largest=True)
    e_prizes[e_prizes < topk_e_values[-1]] = 0.0; last = topk_e
    for k in range(topk_e):
        ind = e_prizes == topk_e_values[k]; value = min((topk_e - k) / sum(ind), last); e_prizes[ind] = value; last = value * (1 - c)
    cost_e = min(cost_e, e_prizes.max().item() * (1 - c / 2))
    return n_prizes.numpy(), e_prizes.numpy(), cost_e


def steiner_select(rec, n_prizes, e_prizes, cost_e):
    G = nx.Graph(); h, t = rec["h"], rec["t"]
    best_edge = {}
    for i in range(len(h)):
        u, v = int(h[i]), int(t[i]); w = max(cost_e - float(e_prizes[i]), 1e-3)
        key = (min(u, v), max(u, v))
        if key not in best_edge or w < best_edge[key][0]:
            best_edge[key] = (w, i)
    for (u, v), (w, i) in best_edge.items():
        G.add_edge(u, v, weight=w, tid=i)
    terminals = set(int(v) for v in np.nonzero(n_prizes > 0)[0]) | {int(h[i]) for i in np.nonzero(e_prizes > cost_e)[0]} | {int(t[i]) for i in np.nonzero(e_prizes > cost_e)[0]}
    free_edges = [int(i) for i in np.nonzero(e_prizes > cost_e)[0]]
    terminals = [v for v in terminals if v in G]
    if not terminals:
        return free_edges
    root = int(np.argmax(n_prizes)) if n_prizes.max() > 0 else terminals[0]
    if root not in G:
        root = terminals[0]
    comp = nx.node_connected_component(G, root); term = [v for v in terminals if v in comp]
    if len(term) < 2:
        return free_edges
    T = steiner_tree(G, term, weight="weight")
    sel = [G[u][v]["tid"] for u, v in T.edges()]
    return list(dict.fromkeys(sel + free_edges))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--emb-dir", required=True); ap.add_argument("--scores", default=None)
    ap.add_argument("--out", required=True); ap.add_argument("--ks", nargs="+", type=int, default=[25, 50, 100])
    ap.add_argument("--topk", type=int, default=3); ap.add_argument("--topk-e", type=int, default=3); ap.add_argument("--cost-e", type=float, default=0.5)
    args = ap.parse_args()
    cache = EmbCache(args.emb_dir); recs = pickle.load(open(args.pkl, "rb")); scores = pickle.load(open(args.scores, "rb")) if args.scores else {}
    sels = {}; sizes = []; t0 = time.time()
    for qi, rec in enumerate(recs):
        if len(rec["h"]) == 0 or rec["gold_mask"].sum() == 0:
            continue
        x = cache.lookup(rec["ent_labels"]); rel = cache.lookup(rec["rel_labels"]); edge_attr = rel[torch.tensor(rec["r"].astype(np.int64))]
        q = cache.question(rec["question"])[0]
        n_pr, e_pr, ce = prizes_official(x, edge_attr, q, args.topk, args.topk_e, args.cost_e)
        try:
            sel_ids = steiner_select(rec, n_pr, e_pr, ce)
        except Exception as ex:
            sel_ids = []
        if sel_ids:
            cs = e_pr[sel_ids]; sel_ids = [sel_ids[i] for i in np.argsort(-cs)]
        sizes.append(len(sel_ids)); sc = scores.get(rec["id"]); sels[rec["id"]] = {}
        for k in args.ks:
            sels[rec["id"]][("gret", k)] = sel_ids[:k]
            if sc is not None:
                f = list(sel_ids[:k]); st = set(f)
                for i in np.argsort(-sc):
                    if len(f) >= k:
                        break
                    if int(i) not in st:
                        f.append(int(i)); st.add(int(i))
                sels[rec["id"]][("gret_fill", k)] = f
        if qi % 300 == 0:
            print(qi, f"{time.time()-t0:.0f}s mean size {np.mean(sizes):.1f}", flush=True)
    pickle.dump(sels, open(args.out, "wb"), protocol=4)
    print("mean selected triples", np.mean(sizes), "median", np.median(sizes))
    agg = defaultdict(lambda: defaultdict(list))
    for rec in recs:
        if rec["id"] not in sels:
            continue
        for (name, k), sel in sels[rec["id"]].items():
            m = evaluate(rec, sel, k)
            for tt in list(rec["test_type"]) + ["ALL"]:
                for mk, mv in m.items():
                    if mv is not None:
                        agg[(name, k, tt)][mk].append(mv)
    for tt in ["ALL", "in_distribution", "unseen_relation_type", "unseen_graph_type"]:
        print("==", tt)
        for k in args.ks:
            for name in ("gret", "gret_fill"):
                d = agg.get((name, k, tt))
                if d:
                    print(f"{name:10s} K={k:4d} recall {np.mean(d['recall']):.3f} prec {np.mean(d['precision']):.3f} ansR {np.mean(d['ans_recall']):.3f} n_sel {np.mean(d['n']):.1f} n={len(d['recall'])}")


if __name__ == "__main__":
    main()
