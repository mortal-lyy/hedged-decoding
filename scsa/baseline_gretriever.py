"""G-Retriever official PCST retrieval applied to GTSQA records.
The prize/cost construction below is copied verbatim from the official `retrieval_via_pcst` (G-Retriever repo,
src/dataset/utils/retrieval.py); the only change is that we return the indices of the selected edges instead of a
remapped Data object + CSV description, so that we can score the selection against gold triples.

python baseline_gretriever.py --pkl test.pkl --emb-dir EMB --scores scores.pkl --out sel_gret.pkl --topk 10 --topk-e 10 --cost-e 0.5
"""
import argparse, pickle, time
from collections import defaultdict
import numpy as np
import torch
from pcst_fast import pcst_fast
from retriever import EmbCache
from assemble import evaluate


def pcst_select_edges(x, edge_index, edge_attr, q_emb, topk=3, topk_e=3, cost_e=0.5):
    """Official G-Retriever PCST logic; returns selected original edge indices."""
    c = 0.01
    num_nodes = x.size(0); num_edges_all = edge_index.size(1)
    root = -1; num_clusters = 1; pruning = 'gw'; verbosity_level = 0
    if topk > 0:
        n_prizes = torch.nn.CosineSimilarity(dim=-1)(q_emb, x)
        topk = min(topk, num_nodes)
        _, topk_n_indices = torch.topk(n_prizes, topk, largest=True)
        n_prizes = torch.zeros_like(n_prizes)
        n_prizes[topk_n_indices] = torch.arange(topk, 0, -1).float()
    else:
        n_prizes = torch.zeros(num_nodes)
    if topk_e > 0:
        e_prizes = torch.nn.CosineSimilarity(dim=-1)(q_emb, edge_attr)
        topk_e = min(topk_e, e_prizes.unique().size(0))
        topk_e_values, _ = torch.topk(e_prizes.unique(), topk_e, largest=True)
        e_prizes[e_prizes < topk_e_values[-1]] = 0.0
        last_topk_e_value = topk_e
        for k in range(topk_e):
            indices = e_prizes == topk_e_values[k]
            value = min((topk_e - k) / sum(indices), last_topk_e_value)
            e_prizes[indices] = value
            last_topk_e_value = value * (1 - c)
        cost_e = min(cost_e, e_prizes.max().item() * (1 - c / 2))
    else:
        e_prizes = torch.zeros(num_edges_all)
    costs, edges, vritual_n_prizes, virtual_edges, virtual_costs = [], [], [], [], []
    mapping_n, mapping_e = {}, {}
    for i, (src, dst) in enumerate(edge_index.T.numpy()):
        prize_e = e_prizes[i]
        if prize_e <= cost_e:
            mapping_e[len(edges)] = i
            edges.append((src, dst)); costs.append(cost_e - prize_e)
        else:
            virtual_node_id = num_nodes + len(vritual_n_prizes)
            mapping_n[virtual_node_id] = i
            virtual_edges.append((src, virtual_node_id)); virtual_edges.append((virtual_node_id, dst))
            virtual_costs.append(0); virtual_costs.append(0)
            vritual_n_prizes.append(prize_e - cost_e)
    prizes = np.concatenate([n_prizes.numpy(), np.array(vritual_n_prizes, dtype=np.float64)])
    num_edges = len(edges)
    if len(virtual_costs) > 0:
        costs = np.array(costs + virtual_costs, dtype=np.float64); edges = np.array(edges + virtual_edges)
    else:
        costs = np.array(costs, dtype=np.float64); edges = np.array(edges)
    vertices, sel = pcst_fast(edges, prizes, costs, root, num_clusters, pruning, verbosity_level)
    selected_edges = [mapping_e[e] for e in sel if e < num_edges]
    virtual_vertices = vertices[vertices >= num_nodes]
    if len(virtual_vertices) > 0:
        selected_edges = selected_edges + [mapping_n[i] for i in virtual_vertices]
    return [int(e) for e in selected_edges]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--emb-dir", required=True); ap.add_argument("--scores", default=None)
    ap.add_argument("--out", required=True); ap.add_argument("--ks", nargs="+", type=int, default=[25, 50, 100])
    ap.add_argument("--topk", type=int, default=3); ap.add_argument("--topk-e", type=int, default=3); ap.add_argument("--cost-e", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    cache = EmbCache(args.emb_dir)
    recs = pickle.load(open(args.pkl, "rb")); scores = pickle.load(open(args.scores, "rb")) if args.scores else {}
    if args.limit:
        recs = recs[: args.limit]
    sels = {}; sizes = []; t0 = time.time()
    for qi, rec in enumerate(recs):
        if len(rec["h"]) == 0 or rec["gold_mask"].sum() == 0:
            continue
        x = cache.lookup(rec["ent_labels"]); rel = cache.lookup(rec["rel_labels"])
        edge_index = torch.tensor(np.stack([rec["h"], rec["t"]]).astype(np.int64))
        edge_attr = rel[torch.tensor(rec["r"].astype(np.int64))]
        q = cache.question(rec["question"])[0]
        try:
            sel_ids = pcst_select_edges(x, edge_index, edge_attr, q, args.topk, args.topk_e, args.cost_e)
        except Exception as ex:
            sel_ids = []; n_fail = globals().get("N_FAIL", 0) + 1; globals()["N_FAIL"] = n_fail
            if n_fail <= 3:
                print(f"[warn] PCST failed on question {rec['id']}: {type(ex).__name__}: {ex}", flush=True)
        # order selected edges by edge prize (cosine to question) for truncation at small K; dedupe
        sel_ids = list(dict.fromkeys(sel_ids))
        if sel_ids:
            cs = torch.nn.CosineSimilarity(dim=-1)(q, edge_attr[sel_ids]).numpy()
            sel_ids = [sel_ids[i] for i in np.argsort(-cs)]
        sizes.append(len(sel_ids))
        sc = scores.get(rec["id"]); sels[rec["id"]] = {}
        for k in args.ks:
            sels[rec["id"]][("gret", k)] = sel_ids[:k]
            if sc is not None:
                fill = list(sel_ids[:k]); st = set(fill)
                for i in np.argsort(-sc):
                    if len(fill) >= k:
                        break
                    if int(i) not in st:
                        fill.append(int(i)); st.add(int(i))
                sels[rec["id"]][("gret_fill", k)] = fill
        if qi % 300 == 0:
            print(qi, f"{time.time()-t0:.0f}s mean size {np.mean(sizes):.1f}", flush=True)
    pickle.dump(sels, open(args.out, "wb"), protocol=4)
    print("mean selected triples", np.mean(sizes), "median", np.median(sizes))
    print("PCST failures", globals().get("N_FAIL", 0), "empty selections", sum(1 for z in sizes if z == 0), "of", len(sizes))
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
