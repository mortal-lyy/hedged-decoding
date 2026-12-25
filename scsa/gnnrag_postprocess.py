"""Post-process official GNN-RAG (ReaRev) test.info into retrieval selections (union of shortest paths seed->candidate),
then evaluate with our metrics. Candidates = ReaRev's 'cand' list (entities with cumulative prob up to eps), top-m.

python gnnrag_postprocess.py --info checkpoint/xxx_test.info --test-json gnnrag_gtsqa/test.json --pkl test.pkl --scores scores.pkl --out sel.pkl --top-m 5
"""
import argparse, json, pickle
from collections import defaultdict
import numpy as np
from gnnrag_baseline import bfs_paths
from assemble import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--info", required=True); ap.add_argument("--test-json", required=True); ap.add_argument("--pkl", required=True)
    ap.add_argument("--scores", default=None); ap.add_argument("--out", required=True); ap.add_argument("--top-m", type=int, default=5)
    ap.add_argument("--ks", nargs="+", type=int, default=[25, 50, 100])
    args = ap.parse_args()
    recs = {r["id"]: r for r in pickle.load(open(args.pkl, "rb"))}
    order = [json.loads(l)["id"] for l in open(args.test_json, encoding="utf-8")]
    infos = [json.loads(l) for l in open(args.info, encoding="utf-8")]
    assert len(infos) == len(order), (len(infos), len(order))
    scores = pickle.load(open(args.scores, "rb")) if args.scores else {}
    sels = {}; hit = defaultdict(list)
    for qid_str, info in zip(order, infos):
        rec = recs[int(qid_str)]
        label2id = {s: i for i, s in enumerate(rec["ent_labels"])}
        cands = [label2id[c] for c, p in info.get("cand", []) if c in label2id][: args.top_m]
        for m in (5, 10, 20):
            cm = [label2id[c] for c, p in info.get("cand", []) if c in label2id][:m]
            hit[m].append(float(any(a in cm for a in rec["answer_ids"])))
        adj = defaultdict(list)
        for i in range(len(rec["h"])):
            adj[rec["h"][i]].append((rec["t"][i], i)); adj[rec["t"][i]].append((rec["h"][i], i))
        chosen, seen = [], set()
        for a in cands:
            for s in rec["seed_ids"]:
                for tid in sorted(bfs_paths(adj, s, a)):
                    if tid not in seen:
                        seen.add(tid); chosen.append(int(tid))
        sc = scores.get(rec["id"]); sels[rec["id"]] = {}
        for k in args.ks:
            sels[rec["id"]][("gnnrag_off", k)] = chosen[:k]
            if sc is not None:
                fill = list(chosen[:k]); st = set(fill)
                for i in np.argsort(-sc):
                    if len(fill) >= k:
                        break
                    if int(i) not in st:
                        fill.append(int(i)); st.add(int(i))
                sels[rec["id"]][("gnnrag_off_fill", k)] = fill
    pickle.dump(sels, open(args.out, "wb"), protocol=4)
    print("official ReaRev candidate hit@5/10/20:", {m: round(float(np.mean(v)), 3) for m, v in hit.items()})
    agg = defaultdict(lambda: defaultdict(list))
    for qid, d in sels.items():
        rec = recs[qid]
        if rec["gold_mask"].sum() == 0:
            continue
        for (name, k), sel in d.items():
            m = evaluate(rec, sel, k)
            for tt in list(rec["test_type"]) + ["ALL"]:
                for mk, mv in m.items():
                    if mv is not None:
                        agg[(name, k, tt)][mk].append(mv)
    for tt in ["ALL", "in_distribution", "unseen_relation_type", "unseen_graph_type"]:
        print("==", tt)
        for k in args.ks:
            for name in ("gnnrag_off", "gnnrag_off_fill"):
                d = agg.get((name, k, tt))
                if d:
                    print(f"{name:16s} K={k:4d} recall {np.mean(d['recall']):.3f} prec {np.mean(d['precision']):.3f} ansR {np.mean(d['ans_recall']):.3f} n_sel {np.mean(d['n']):.1f} n={len(d['recall'])}")


if __name__ == "__main__":
    main()
