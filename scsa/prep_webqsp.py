"""Convert WebQSP (ml1996/webqsp, RoG-format question-specific graphs) into our record format.
Gold = SubgraphRAG-style shortest-path triples between q_entity and a_entity (no gold subgraph exists for WebQSP).
python prep_webqsp.py --parquets test-*.parquet --out webqsp_test.pkl
"""
import argparse, pickle, re, time
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq
from prep_gtsqa import directed_shortest_path_triples, bfs_dist

MID_RE = re.compile(r"^(m|g)\.[0-9a-z_]+$")


def process_row(row, qid):
    graph = row["graph"]
    ent_index, rel_index, ent_labels, rel_labels = {}, {}, [], []
    h = np.empty(len(graph), dtype=np.int32); r = np.empty(len(graph), dtype=np.int32); t = np.empty(len(graph), dtype=np.int32)
    for i, (hs, rs, ts) in enumerate(graph):
        for s in (hs, ts):
            if s not in ent_index:
                ent_index[s] = len(ent_labels); ent_labels.append(s)
        if rs not in rel_index:
            rel_index[rs] = len(rel_labels); rel_labels.append(rs)
        h[i] = ent_index[hs]; r[i] = rel_index[rs]; t[i] = ent_index[ts]
    seed_ids = sorted({ent_index[s] for s in row["q_entity"] if s in ent_index})
    answer_ids = sorted({ent_index[s] for s in row["a_entity"] if s in ent_index})
    gold_mask = np.zeros(len(graph), dtype=bool)
    if seed_ids and answer_ids and len(graph):
        sp = directed_shortest_path_triples(h, t, len(ent_labels), seed_ids, answer_ids)
        if sp:
            gold_mask[list(sp)] = True
    # sketch (proxy): undirected shortest distance seed -> nearest answer in the full candidate graph
    adj = defaultdict(set)
    for i in range(len(graph)):
        adj[h[i]].add(t[i]); adj[t[i]].add(h[i])
    depths = []
    for s in seed_ids:
        d = bfs_dist(adj, s, 4) if s in adj else {}
        ds = [d[a] for a in answer_ids if a in d]
        depths.append(min(ds) if ds else -1)
    sketch = dict(seed_depths=depths, join=len(seed_ids) > 1, n_gold=int(gold_mask.sum()), n_inter=0)
    return dict(id=qid, qid_str=row["id"], question=row["question"], test_type=[], n_hops=max(depths) if depths else -1,
                graph_isomorphism="", redundant=False, ent_labels=ent_labels, rel_labels=rel_labels, h=h, r=r, t=t,
                seed_ids=seed_ids, answer_ids=answer_ids, gold_mask=gold_mask, sp_mask=gold_mask.copy(), sketch=sketch,
                answers_text=list(row["answer"]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--parquets", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--id-offset", type=int, default=0)
    args = ap.parse_args()
    recs = []; t0 = time.time(); qid = args.id_offset
    for p in args.parquets:
        for row in pq.read_table(p).to_pylist():
            recs.append(process_row(row, qid)); qid += 1
            if len(recs) % 200 == 0:
                print(len(recs), f"{time.time()-t0:.0f}s", flush=True)
    n_ok = sum(1 for x in recs if x["gold_mask"].sum() > 0)
    print(f"records={len(recs)} with_gold_sp={n_ok} no_seed={sum(1 for x in recs if not x['seed_ids'])} no_answer_in_graph={sum(1 for x in recs if not x['answer_ids'])}")
    print("mean edges", np.mean([len(x['h']) for x in recs]), "mean gold", np.mean([x['gold_mask'].sum() for x in recs]))
    pickle.dump(recs, open(args.out, "wb"), protocol=4); print("saved", args.out)


if __name__ == "__main__":
    main()
