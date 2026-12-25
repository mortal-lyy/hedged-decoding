# -*- coding: utf-8 -*-
"""Build the `*_scores.pkl` files that the GTSQA authors' benchmark code consumes (GCR, RoG, SubgraphRAG / llm_graph_walk,
ToG, PoG under synth-kgqa/benchmarks), from the PUBLISHED candidate graphs.

Why not synth_kgqa/compute_neighs_and_sp.py: that script re-samples a neighbourhood from the full KG with random
subsampling, PPR pruning and a final shuffle, so the regenerated candidate graph differs from the `graph` column that
the dataset publishes and that every number in our paper uses. The benchmark code never needs the sampling itself, only
its output record. This script therefore writes the same record layout, with the candidate graph taken from the
published `graph` column mapped into processed-WikiKG2 ids. All baselines then see exactly our candidate graph.

Record keys (same names and semantics as compute_neighs_and_sp.py):
  id, question, paraphrased_question, seed_nodes, seed_nodes_id, answer_node, answer_node_id, all_answers,
  answer_subgraph (int triples), full_subgraph (QID/PID triples), n_hops, sparql_query, graph_template, answer_triples,
  redundant, topic_entity_id, answer_id, h_id_list, r_id_list, t_id_list, triple_scores, triple_scores_sp,
  seed_answer_paths, seed_answer_paths_sp, non_text_entity_list
Extra keys: orig_tid (position of every kept triple in the published graph = triple index of our proc records, -1 for
  an appended reference triple), test_type.
seed_answer_paths* come from the authors' own compute_seed_answer_sp_paths (imported from synth_kgqa/kg_utils.py).

python make_scores_pkl.py --parquets $SCSA_WORK/data/GTSQA/gtsqa-with-graphs/test-*.parquet --kg-path $KG \
       --out $SCSA_WORK/data/GTSQA_bench/test_def_scores.pkl --json $SCSA_WORK/data/GTSQA_bench/test.json
python make_scores_pkl.py --parquets .../train-*.parquet --kg-path $KG --keep-ids $P/gtsqa_train_ids.json \
       --append-missing-gold --arrays --out $SCSA_WORK/data/GTSQA_bench/train_def_scores.pkl
--arrays stores the id lists as int32 numpy arrays (needed for the training split: Python lists of 27.7k graphs with
up to 28k triples would take tens of GB). The benchmark code only iterates / tensorises them, which works for both.
"""
import argparse, glob, json, os, pickle, re, sys, time, types
import numpy as np
import pyarrow.parquet as pq

QID = re.compile(r"\((Q\d+)\)\s*$"); PID = re.compile(r"\((P\d+)\)\s*$")


def qid_of(s):
    m = QID.search(s); return m.group(1) if m else None


def pid_of(s):
    m = PID.search(s); return m.group(1) if m else None


def load_sp_fn(repo):
    """the authors' compute_seed_answer_sp_paths; kg_utils imports graphviz only for plotting"""
    try:
        import graphviz  # noqa: F401
    except Exception:
        sys.modules["graphviz"] = types.ModuleType("graphviz")
    sys.path.insert(0, os.path.join(repo, "synth_kgqa"))
    from kg_utils import compute_seed_answer_sp_paths
    return compute_seed_answer_sp_paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquets", nargs="+", required=True); ap.add_argument("--kg-path", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--json", default=None, help="also write the light JSON (no graphs) that ToG / PoG read")
    ap.add_argument("--repo", default=os.path.join(os.environ.get("SCSA_WORK", r"D:\scsa_work"), "repos", "synth-kgqa-main"))
    ap.add_argument("--keep-ids", default=None, help="JSON list of question ids to keep (our training ids)")
    ap.add_argument("--append-missing-gold", action="store_true", help="training only: append reference triples absent from the graph (as the authors do)")
    ap.add_argument("--arrays", action="store_true"); ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    sp_fn = load_sp_fn(args.repo)
    node_ids = np.load(os.path.join(args.kg_path, "node_ids.npy"), allow_pickle=True)
    rel_ids = np.load(os.path.join(args.kg_path, "relation_ids.npy"), allow_pickle=True)
    n_rels = len(rel_ids)
    ent = {str(q): i for i, q in enumerate(node_ids)}; rel = {str(p): i for i, p in enumerate(rel_ids)}
    keep = set(json.load(open(args.keep_ids))) if args.keep_ids else None
    files = sorted(f for p in args.parquets for f in glob.glob(p))
    out, light = [], []
    st = dict(rows=0, kept=0, dropped_triples=0, triples=0, no_seed=0, no_answer=0, gold_missing=0, gold=0)
    t0 = time.time()
    for f in files:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                st["rows"] += 1
                if keep is not None and int(row["id"]) not in keep: continue
                seeds = [ent.get(qid_of(s), -1) for s in row["seed_entities"]]; seeds = [s for s in seeds if s >= 0]
                ans = ent.get(qid_of(row["answer_node"]), -1)
                if not seeds: st["no_seed"] += 1; continue
                if ans < 0: st["no_answer"] += 1; continue
                H, R, T, O = [], [], [], []
                for i, (hs, rs, ts) in enumerate(row["graph"]):
                    h, r, t = ent.get(qid_of(hs), -1), rel.get(pid_of(rs), -1), ent.get(qid_of(ts), -1)
                    if h < 0 or r < 0 or t < 0: st["dropped_triples"] += 1; continue
                    H.append(h); R.append(r); T.append(t); O.append(i)
                st["triples"] += len(row["graph"])
                gt = []
                for hs, rs, ts in row["answer_subgraph"]:
                    h, r, t = ent.get(qid_of(hs), -1), rel.get(pid_of(rs), -1), ent.get(qid_of(ts), -1)
                    if min(h, r, t) >= 0: gt.append([h, r, t])
                pos = {}
                for j, k in enumerate(zip(H, R, T)): pos.setdefault(k, []).append(j)
                scores = np.zeros(len(H))
                for g in gt:
                    st["gold"] += 1
                    js = pos.get(tuple(g))
                    if js: scores[js] = 1.0
                    else:
                        st["gold_missing"] += 1
                        if args.append_missing_gold:
                            H.append(g[0]); R.append(g[1]); T.append(g[2]); O.append(-1); scores = np.append(scores, 1.0)
                trip = list(zip(H, R, T))
                sp_scores, sp_paths = sp_fn(trip, seeds, [ans], n_rels)
                rec = dict(
                    id=int(row["id"]), question=row["question"], paraphrased_question=row["paraphrased_question"] or row["question"],
                    seed_nodes=list(row["seed_entities"]), seed_nodes_id=seeds, answer_node=row["answer_node"], answer_node_id=ans,
                    all_answers=list(row["all_answers_wikikg2"]), answer_subgraph=gt,
                    full_subgraph=[list(x) for x in row["full_answer_subgraph_wikikg2"]], n_hops=int(row["n_hops"]),
                    sparql_query=row["sparql_query"], graph_template=row["graph_isomorphism"], answer_triples=[list(x) for x in row["answer_subgraph"]],
                    redundant=bool(row["redundant"]), test_type=list(row["test_type"] or []),
                    topic_entity_id=seeds, answer_id=[ans], non_text_entity_list=[],
                    seed_answer_paths=sp_fn(gt, seeds, [ans], n_rels)[1], seed_answer_paths_sp=sp_paths)
                cast = (lambda x, dt: np.asarray(x, dtype=dt)) if args.arrays else (lambda x, dt: [dt(v).item() for v in x])
                rec.update(h_id_list=cast(H, np.int32), r_id_list=cast(R, np.int32), t_id_list=cast(T, np.int32), orig_tid=cast(O, np.int32),
                           triple_scores=cast(scores, np.float32), triple_scores_sp=cast(sp_scores, np.float32))
                out.append(rec); st["kept"] += 1
                light.append({k: v for k, v in rec.items() if k in ("id", "question", "seed_nodes", "seed_nodes_id", "answer_node", "answer_node_id",
                                                                    "all_answers", "answer_subgraph", "full_subgraph", "n_hops", "test_type")})
                if st["kept"] % 500 == 0: print(st["kept"], f"{time.time()-t0:.0f}s", flush=True)
                if args.limit and st["kept"] >= args.limit: break
            if args.limit and st["kept"] >= args.limit: break
        if args.limit and st["kept"] >= args.limit: break
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pickle.dump(out, open(args.out, "wb"), protocol=4)
    if args.json: json.dump(light, open(args.json, "w"))
    print(json.dumps(st)); print(f"triples not mappable into the processed KG: {st['dropped_triples'] / max(1, st['triples']):.4%}; "
                                 f"reference triples absent from the graph: {st['gold_missing']}/{st['gold']}")
    print("saved", args.out, len(out))


if __name__ == "__main__":
    main()
