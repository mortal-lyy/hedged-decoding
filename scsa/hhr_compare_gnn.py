"""Item 8c: compare hypothesis weighting sources on the SAME hypothesis set (feats built by hyp_rerank.build):
  (a) HHR learned reranker (MLP on 16 path-level features)
  (b) GNN node scorer (GNN-RAG-style answer-node model): weight of hypothesis (z, a) = GNN probability of node a
  (c) path-cost heuristic (coverage first, then lowest summed path cost)
  (d) triple-score heuristic: mean triple score of the hypothesis path set
Each weighting -> softmax(tau) -> expected-coverage greedy -> fill to K; reports candidate-answer recall and triple recall.

python hhr_compare_gnn.py --pkl test.pkl --scores scores.pkl --feats feats_test.pkl --ckpt rerank.pt --gnn gnn.pt --emb-dir EMB --tau 0.25 --ks 25 50 100
"""
import argparse, pickle, json
from collections import defaultdict
import numpy as np
import torch
from assemble import fill, evaluate
from hyp_rerank import Reranker, cand_recall
from retriever import EmbCache
from gnnrag_baseline import AnswerGNNStable, AnswerGNN, tensors


def ec_order(hy, lg, tau):
    w = np.exp((lg - lg.max()) / tau); w /= w.sum(); gain = defaultdict(float)
    for hyp, wt in zip(hy, w):
        for tid in hyp["triples"]:
            gain[tid] += wt / len(hyp["triples"])
    return [tid for tid, _ in sorted(gain.items(), key=lambda kv: -kv[1])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--scores", required=True); ap.add_argument("--feats", required=True)
    ap.add_argument("--ckpt", required=True); ap.add_argument("--gnn", required=True); ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--tau", type=float, default=0.25); ap.add_argument("--ks", nargs="+", type=int, default=[25, 50, 100]); ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recs = pickle.load(open(args.pkl, "rb")); scores = pickle.load(open(args.scores, "rb")); feats = pickle.load(open(args.feats, "rb"))
    cache = EmbCache(args.emb_dir)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False); mu, sd = ck["mu"], ck["sd"]
    rr = Reranker(feat_idx=ck.get("feat_idx")); rr.load_state_dict(ck["state"]); rr.eval()
    gk = torch.load(args.gnn, map_location="cpu")
    gnn = (AnswerGNNStable if gk.get("variant") == "stable" else AnswerGNN)(gk["dim"]).to(device); gnn.load_state_dict(gk["state"]); gnn.eval()
    per = defaultdict(lambda: defaultdict(list)); cr = defaultdict(lambda: defaultdict(list)); bootd = defaultdict(list)
    with torch.no_grad():
        for rec in recs:
            hy = feats.get(rec["id"]); s = scores.get(rec["id"])
            if not hy or s is None or rec["gold_mask"].sum() == 0:
                continue
            x = torch.from_numpy((np.stack([h["feats"] for h in hy]) - mu) / sd)
            lg_hhr = rr(x).numpy()
            h, r, t, q, ent, rel, topic = tensors(rec, cache, device)
            node = gnn(h, r, t, q, ent, rel, topic).cpu().numpy()
            node_lp = np.log(np.clip(node, 1e-6, 1.0)) if node.min() >= 0 and node.max() <= 1 else node
            lg_gnn = np.array([node_lp[hh["a"]] for hh in hy], dtype=np.float32)
            lg_cost = np.array([-hh["feats"][2] - 1000 * (1 - hh["feats"][1]) for hh in hy], dtype=np.float32)
            lg_tsc = np.array([hh["feats"][13] * 10 for hh in hy], dtype=np.float32)
            W = {"hhr": lg_hhr, "gnn_node": lg_gnn, "path_cost": lg_cost / 5.0, "triple_score": lg_tsc}
            m_q = {}
            for name, lg in W.items():
                for m, v in cand_recall(hy, lg.tolist()).items():
                    cr[name][m].append(v)
                order = ec_order(hy, lg, args.tau)
                for K in args.ks:
                    sel = fill(order, s, K); mt = evaluate(rec, sel, K); m_q[(name, K)] = mt["recall"]
                    for tt in list(rec["test_type"]) + ["ALL"]:
                        per[(name, K, tt)]["recall"].append(mt["recall"]); per[(name, K, tt)]["ans"].append(mt["ans_recall"] or 0.0)
            for K in args.ks:
                bootd[K].append(m_q[("hhr", K)] - m_q[("gnn_node", K)])
    out = {}
    print("candidate-answer recall@5/10/20:", {n: {m: round(float(np.mean(v)), 3) for m, v in d.items()} for n, d in cr.items()})
    out["cand_recall"] = {n: {m: float(np.mean(v)) for m, v in d.items()} for n, d in cr.items()}
    for tt in ["ALL", "in_distribution", "unseen_relation_type", "unseen_graph_type"]:
        print("==", tt)
        for K in args.ks:
            row = " ".join(f"{n}:{np.mean(per[(n, K, tt)]['recall']):.3f}/{np.mean(per[(n, K, tt)]['ans']):.3f}" for n in W)
            print(f"K={K:4d} n={len(per[('hhr', K, tt)]['recall']):4d} {row}")
            out[f"{K}|{tt}"] = {n: dict(recall=float(np.mean(per[(n, K, tt)]["recall"])), ans=float(np.mean(per[(n, K, tt)]["ans"]))) for n in W}
    rng = np.random.default_rng(0)
    for K in args.ks:
        d = np.array(bootd[K]); b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
        print(f"hhr - gnn_node recall@{K}: {d.mean():+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}]")
        out[f"hhr-gnn|{K}"] = dict(d=float(d.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)))
    json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
