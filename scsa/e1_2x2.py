"""E1: 2x2 (+ intermediate) attribution. Rows = scoring model {gnn: GNN-RAG-style answer-node model, unit edge costs;
triple: SubgraphRAG-style triple scorer, edge cost -log s}. Columns = selection {(k structures, m candidates)}:
(1,1) = MAP (single uniform depth-2 structure, best candidate), (1,5) answer hedging only, (5,1) structure hedging only,
(5,5) full hedging. Selection = expected-coverage greedy over (structure, candidate) hypotheses. Reported with and
without top-K fill from the triple scorer (fill is identical for both rows).

python e1_2x2.py --pkl test.pkl --scores scores.pkl --gnn gnn8_gte.pt --emb-dir EMB --ks 25 50 100 --out e1.json
"""
import argparse, json, pickle
from collections import defaultdict
import numpy as np
import torch
from assemble import bounded_dijkstra, path_triples, top_joint_sketches, fill, evaluate, EPS
from retriever import EmbCache
from gnnrag_baseline import AnswerGNNStable, AnswerGNN, tensors

PRIOR = [0.74, 0.22, 0.035, 0.004, 0.001]
COLS = [(1, 1), (1, 5), (5, 1), (5, 5)]


def hedged_order(adj, seeds, combos, cand_score, m, tau=1.0):
    """cand_score: None -> use -path cost (triple row); else array of node scores (gnn row)."""
    seed_set = set(seeds); hyps = []
    for depths, pz in combos:
        reach, parents = [], []
        for s_, d in zip(seeds, depths):
            oc, par = bounded_dijkstra(adj, s_, d, len(adj)); reach.append(oc); parents.append(par)
        cand = defaultdict(lambda: [0.0, 0])
        for oc in reach:
            for v, (c, d) in oc.items():
                if v not in seed_set:
                    cand[v][0] += c; cand[v][1] += 1
        if not cand:
            continue
        need = len(seeds)
        sc = {v: (-c if cand_score is None else float(cand_score[v])) for v, (c, _) in cand.items()}
        ranked = sorted(cand.items(), key=lambda kv: (-(kv[1][1] >= need), -kv[1][1], -sc[kv[0]]))[:m]
        vals = np.array([sc[v] for v, _ in ranked]); wa = np.exp((vals - vals.max()) / tau); wa /= wa.sum()
        for (v, _), pa in zip(ranked, wa):
            tr = set()
            for oc, par in zip(reach, parents):
                if v in oc:
                    tr.update(path_triples(par, v, oc[v][1]))
            if tr:
                hyps.append((pz * float(pa), tr))
    gain = defaultdict(float)
    for wt, tr in hyps:
        for tid in tr:
            gain[tid] += wt / len(tr)
    return [tid for tid, _ in sorted(gain.items(), key=lambda kv: -kv[1])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--scores", required=True); ap.add_argument("--gnn", required=True)
    ap.add_argument("--emb-dir", required=True); ap.add_argument("--ks", nargs="+", type=int, default=[25, 50, 100]); ap.add_argument("--out", required=True)
    ap.add_argument("--dump-perq", default=None, help="JSON path: per-question recalls plus gnn gold-answer rank (structure-condition analysis)")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recs = pickle.load(open(args.pkl, "rb")); scores = pickle.load(open(args.scores, "rb")); cache = EmbCache(args.emb_dir)
    gk = torch.load(args.gnn, map_location="cpu")
    gnn = (AnswerGNNStable if gk.get("variant") == "stable" else AnswerGNN)(gk["dim"]).to(device); gnn.load_state_dict(gk["state"]); gnn.eval()
    per = defaultdict(lambda: defaultdict(list)); perq = defaultdict(dict); extra = {}
    with torch.no_grad():
        for qi, rec in enumerate(recs):
            s = scores.get(rec["id"])
            if s is None or len(s) == 0 or rec["gold_mask"].sum() == 0 or not rec["seed_ids"]:
                continue
            h, t, n, seeds = rec["h"], rec["t"], len(rec["ent_labels"]), rec["seed_ids"]
            node = gnn(*tensors(rec, cache, device)).cpu().numpy()
            ans = set(int(a) for a in rec["answer_ids"] if int(a) < n)
            gr = int((node > max(float(node[a]) for a in ans)).sum()) if ans else None
            extra[rec["id"]] = dict(gold_rank=gr, test_type=list(rec["test_type"]))
            adj_t = [[] for _ in range(n)]; adj_g = [[] for _ in range(n)]; w = -np.log(s + EPS)
            for i in range(len(h)):
                adj_t[h[i]].append((t[i], i, w[i])); adj_t[t[i]].append((h[i], i, w[i]))
                adj_g[h[i]].append((t[i], i, 1.0)); adj_g[t[i]].append((h[i], i, 1.0))
            prior = np.array([PRIOR] * len(seeds))
            for k, m in COLS:
                combos = [([2] * len(seeds), 1.0)] if k == 1 else top_joint_sketches(prior, k)
                orders = {"triple": hedged_order(adj_t, seeds, combos, None, m), "gnn": hedged_order(adj_g, seeds, combos, node, m)}
                for row, order in orders.items():
                    for K in args.ks:
                        for variant, sel in (("nofill", order[:K]), ("fill", fill(order, s, K))):
                            mt = evaluate(rec, sel, K); key = (row, k, m, variant, K)
                            perq[rec["id"]][key] = mt["recall"]
                            for tt in list(rec["test_type"]) + ["ALL"]:
                                per[key + (tt,)]["recall"].append(mt["recall"]); per[key + (tt,)]["ans"].append(mt["ans_recall"] or 0.0); per[key + (tt,)]["n"].append(mt["n"])
            if qi % 300 == 0:
                print(qi, flush=True)
    out = {}
    for variant in ("nofill", "fill"):
        for K in args.ks:
            for tt in ("ALL", "unseen_graph_type", "in_distribution", "unseen_relation_type"):
                print(f"\n[{variant}] K={K} {tt}: recall / ansR / mean size")
                for row in ("gnn", "triple"):
                    cells = []
                    for k, m in COLS:
                        d = per[(row, k, m, variant, K, tt)]
                        cells.append(f"k{k}m{m}: {np.mean(d['recall']):.3f}/{np.mean(d['ans']):.3f}/{np.mean(d['n']):.0f}")
                        out[f"{variant}|{K}|{tt}|{row}|k{k}m{m}"] = dict(recall=float(np.mean(d["recall"])), ans=float(np.mean(d["ans"])), size=float(np.mean(d["n"])), n=len(d["recall"]))
                    print(f"  {row:7s} " + " | ".join(cells))
    rng = np.random.default_rng(0); ids = list(perq)
    print("\npaired bootstrap (ALL):")
    for variant in ("nofill", "fill"):
        for K in args.ks:
            for row in ("gnn", "triple"):
                for (ka, ma), (kb, mb) in (((5, 5), (1, 1)), ((5, 1), (1, 1)), ((1, 5), (1, 1)), ((5, 5), (1, 5))):
                    d = np.array([perq[i][(row, ka, ma, variant, K)] - perq[i][(row, kb, mb, variant, K)] for i in ids])
                    b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
                    print(f"  [{variant}] K={K} {row:7s} k{ka}m{ma} - k{kb}m{mb}: {d.mean():+.4f} [{np.percentile(b,2.5):+.4f},{np.percentile(b,97.5):+.4f}]")
                    out[f"boot|{variant}|{K}|{row}|k{ka}m{ma}-k{kb}m{mb}"] = dict(d=float(d.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)))
            d = np.array([perq[i][("triple", 5, 5, variant, K)] - perq[i][("gnn", 5, 5, variant, K)] for i in ids])
            b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
            print(f"  [{variant}] K={K} triple-gnn at k5m5: {d.mean():+.4f} [{np.percentile(b,2.5):+.4f},{np.percentile(b,97.5):+.4f}]")
    json.dump(out, open(args.out, "w"), indent=1)
    if args.dump_perq:
        dump = {}
        for qid, d in perq.items():
            row = dict(extra.get(qid, {}))
            row.update({"|".join(map(str, k)): float(v) for k, v in d.items()})
            dump[qid] = row
        json.dump(dump, open(args.dump_perq, "w"))
        print("per-question dump ->", args.dump_perq)


if __name__ == "__main__":
    main()
