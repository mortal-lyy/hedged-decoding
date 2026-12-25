"""Preprocess GTSQA (with-graphs) parquet files into compact per-question records.

Output: a pickle with a list of dicts, each:
  id, question, test_type, n_hops, graph_isomorphism, redundant
  ent_labels: list[str]  (entity strings "label (QID)")
  rel_labels: list[str]
  h, r, t: np.int32 arrays (triple ids)
  seed_ids: list[int]      answer_ids: list[int]
  gold_mask: np.bool_ (triples in full_answer_subgraph_wikikg2)
  sp_mask:   np.bool_ (SubgraphRAG-style shortest-path triples seeds<->answers)
  sketch: dict(seed_depths=list[int], n_inter=int, join=bool, n_gold=int)
"""
import argparse, pickle, re, sys, time
from collections import defaultdict, deque
import numpy as np
import pyarrow.parquet as pq

QID_RE = re.compile(r"\((Q\d+)\)\s*$")
PID_RE = re.compile(r"\((P\d+)\)\s*$")


def qid_of(s):
    m = QID_RE.search(s)
    return m.group(1) if m else None


def pid_of(s):
    m = PID_RE.search(s)
    return m.group(1) if m else None


def bfs_dist(adj, src, max_d=6):
    dist = {src: 0}
    dq = deque([src])
    while dq:
        u = dq.popleft()
        if dist[u] >= max_d:
            continue
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                dq.append(v)
    return dist


def directed_shortest_path_triples(h, t, n_ent, srcs, dsts, max_paths=200):
    """Return set of triple ids lying on any shortest directed path src->dst (both directions tried),
    mimicking SubgraphRAG's weak supervision (all shortest paths, capped)."""
    out_adj = defaultdict(list)  # u -> list of (v, triple_id)
    in_adj = defaultdict(list)
    for i in range(len(h)):
        out_adj[h[i]].append((t[i], i))
        in_adj[t[i]].append((h[i], i))
    chosen = set()

    def all_sp(adj, s, d):
        # BFS layered parents
        dist = {s: 0}
        parents = defaultdict(list)
        dq = deque([s])
        found = None
        while dq:
            u = dq.popleft()
            if found is not None and dist[u] >= found:
                break
            for v, tid in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    dq.append(v)
                    parents[v].append((u, tid))
                elif dist[v] == dist[u] + 1:
                    parents[v].append((u, tid))
                if v == d and found is None:
                    found = dist[v]
        if d not in dist:
            return None, set()
        # collect triples on all shortest paths (bounded by count)
        tr = set()
        stack = [(d, 0)]
        visited = set()
        cnt = 0
        while stack and cnt < max_paths * 50:
            node, _ = stack.pop()
            cnt += 1
            if node == s or node in visited:
                continue
            visited.add(node)
            for u, tid in parents[node]:
                tr.add(tid)
                stack.append((u, 0))
        return dist[d], tr

    for s in srcs:
        for d in dsts:
            lf, tf = all_sp(out_adj, s, d)
            lb, tb = all_sp(in_adj, s, d)  # path d->s in original graph
            cands = []
            if lf is not None:
                cands.append((lf, tf))
            if lb is not None:
                cands.append((lb, tb))
            if not cands:
                continue
            mn = min(c[0] for c in cands)
            for l, tr in cands:
                if l == mn:
                    chosen |= tr
    return chosen


def process_row(row):
    graph = row["graph"]
    ent_index, rel_index = {}, {}
    ent_labels, rel_labels = [], []
    h = np.empty(len(graph), dtype=np.int32)
    r = np.empty(len(graph), dtype=np.int32)
    t = np.empty(len(graph), dtype=np.int32)
    for i, (hs, rs, ts) in enumerate(graph):
        for s in (hs, ts):
            if s not in ent_index:
                ent_index[s] = len(ent_labels)
                ent_labels.append(s)
        if rs not in rel_index:
            rel_index[rs] = len(rel_labels)
            rel_labels.append(rs)
        h[i] = ent_index[hs]
        r[i] = rel_index[rs]
        t[i] = ent_index[ts]
    qid2id = {}
    for s, i in ent_index.items():
        q = qid_of(s)
        if q is not None and q not in qid2id:
            qid2id[q] = i
    pid2id = {}
    for s, i in rel_index.items():
        p = pid_of(s)
        if p is not None:
            pid2id[p] = i

    seed_ids = []
    for s in row["seed_entities"]:
        if s in ent_index:
            seed_ids.append(ent_index[s])
        else:
            q = qid_of(s)
            if q in qid2id:
                seed_ids.append(qid2id[q])
    seed_ids = sorted(set(seed_ids))
    answer_ids = sorted({qid2id[q] for q in row["all_answers_wikikg2"] if q in qid2id})

    # gold triples by (QID, PID, QID)
    trip_index = defaultdict(list)
    hq = [qid_of(ent_labels[x]) for x in range(len(ent_labels))]
    rp = [pid_of(rel_labels[x]) for x in range(len(rel_labels))]
    for i in range(len(graph)):
        trip_index[(hq[h[i]], rp[r[i]], hq[t[i]])].append(i)
    gold_mask = np.zeros(len(graph), dtype=bool)
    gold_edges = []
    for a, p, b in row["full_answer_subgraph_wikikg2"]:
        ids = trip_index.get((a, p, b), [])
        for i in ids:
            gold_mask[i] = True
        if ids:
            gold_edges.append((qid2id.get(a), qid2id.get(b)))

    # sketch from gold subgraph (undirected)
    gadj = defaultdict(set)
    for a, b in gold_edges:
        if a is None or b is None:
            continue
        gadj[a].add(b)
        gadj[b].add(a)
    seed_depths = []
    for s in seed_ids:
        d = bfs_dist(gadj, s) if s in gadj else {}
        ds = [d[a] for a in answer_ids if a in d]
        seed_depths.append(min(ds) if ds else -1)
    gold_nodes = set(gadj.keys())
    inter = gold_nodes - set(seed_ids) - set(answer_ids)
    # join: an intermediate node adjacent to >=2 distinct seed-branches (degree>=3) or shared by paths
    join = any(len(gadj[x]) >= 3 for x in inter) or (len(answer_ids) > 0 and any(len(gadj[a]) >= 2 for a in answer_ids if a in gadj))
    sketch = dict(seed_depths=seed_depths, n_inter=len(inter), join=bool(join), n_gold=int(gold_mask.sum()))

    sp = directed_shortest_path_triples(h, t, len(ent_labels), seed_ids, answer_ids)
    sp_mask = np.zeros(len(graph), dtype=bool)
    if sp:
        sp_mask[list(sp)] = True

    return dict(
        id=int(row["id"]), question=row["question"], test_type=list(row["test_type"] or []),
        n_hops=int(row["n_hops"]), graph_isomorphism=row["graph_isomorphism"], redundant=bool(row["redundant"]),
        ent_labels=ent_labels, rel_labels=rel_labels, h=h, r=r, t=t,
        seed_ids=seed_ids, answer_ids=answer_ids, gold_mask=gold_mask, sp_mask=sp_mask, sketch=sketch,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquets", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-questions", type=int, default=0)
    ap.add_argument("--skip", type=int, default=0, help="skip the first N rows (complement of an earlier --max-questions subset)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    records = []
    t0 = time.time()
    n_seen = 0
    cols = ["id", "question", "seed_entities", "all_answers_wikikg2", "full_answer_subgraph_wikikg2",
            "n_hops", "graph_isomorphism", "redundant", "test_type", "graph"]
    for pf_path in args.parquets:
        pf = pq.ParquetFile(pf_path)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=cols)
            for row in tbl.to_pylist():
                n_seen += 1
                if n_seen <= args.skip:
                    continue
                records.append(process_row(row))
                if len(records) % 100 == 0:
                    print(f"{len(records)} rows, {time.time()-t0:.0f}s", flush=True)
                if args.max_questions and len(records) >= args.max_questions:
                    break
            if args.max_questions and len(records) >= args.max_questions:
                break
        if args.max_questions and len(records) >= args.max_questions:
            break
    # stats
    n_no_seed = sum(1 for x in records if not x["seed_ids"])
    n_no_ans = sum(1 for x in records if not x["answer_ids"])
    n_no_gold = sum(1 for x in records if x["gold_mask"].sum() == 0)
    n_no_sp = sum(1 for x in records if x["sp_mask"].sum() == 0)
    print(f"records={len(records)} no_seed={n_no_seed} no_answer={n_no_ans} no_gold={n_no_gold} no_sp={n_no_sp}")
    print("mean edges", np.mean([len(x['h']) for x in records]), "mean gold", np.mean([x['gold_mask'].sum() for x in records]),
          "mean sp", np.mean([x['sp_mask'].sum() for x in records]))
    with open(args.out, "wb") as f:
        pickle.dump(records, f, protocol=4)
    print("saved", args.out, f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
