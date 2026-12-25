"""Build sketch-only records from the plain GTSQA train parquet (no graphs) so the sketch posterior can be trained on all ~30k
questions. Also embeds questions and seed labels into the shared cache dir (incremental).
python prep_plain_sketch.py --parquet gtsqa/train.parquet --out train_sketch_all.pkl --emb-dir EMB --model bge
"""
import argparse, json, os, pickle, re
from collections import defaultdict, deque
import numpy as np
import pyarrow.parquet as pq

QID_RE = re.compile(r"\((Q\d+)\)\s*$")


def qid_of(s):
    m = QID_RE.search(s); return m.group(1) if m else None


def bfs(adj, src):
    dist = {src: 0}; dq = deque([src])
    while dq:
        u = dq.popleft()
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1; dq.append(v)
    return dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--emb-dir", required=True); ap.add_argument("--model", required=True)
    args = ap.parse_args()
    tbl = pq.read_table(args.parquet, columns=["id", "question", "seed_entities", "all_answers_wikikg2", "full_answer_subgraph_wikikg2"]).to_pylist()
    recs = []
    for row in tbl:
        seeds = [(s, qid_of(s)) for s in row["seed_entities"]]
        seeds = [(s, q) for s, q in seeds if q]
        answers = set(row["all_answers_wikikg2"])
        adj = defaultdict(set)
        for a, p, b in row["full_answer_subgraph_wikikg2"]:
            adj[a].add(b); adj[b].add(a)
        depths = []
        for s, q in seeds:
            d = bfs(adj, q) if q in adj else {}
            ds = [d[a] for a in answers if a in d]
            depths.append(min(ds) if ds else -1)
        if not seeds or any(x < 1 for x in depths):
            continue
        join = any(len(adj[x]) >= 3 for x in adj if x not in answers and x not in {q for _, q in seeds}) or any(len(adj[a]) >= 2 for a in answers if a in adj)
        # mimic the record format used by sketch.py: ent_labels = seed labels, seed_ids = indices
        recs.append(dict(id=int(row["id"]), question=row["question"], ent_labels=[s for s, _ in seeds], seed_ids=list(range(len(seeds))),
                         sketch=dict(seed_depths=depths, join=bool(join)), test_type=[]))
    print("records", len(recs))
    pickle.dump(recs, open(args.out, "wb"))
    # incremental embedding of new strings
    import torch
    from embed_cache import load_encoder, encode
    lab_f, emb_f = os.path.join(args.emb_dir, "labels.json"), os.path.join(args.emb_dir, "emb.npy")
    q_f, qemb_f = os.path.join(args.emb_dir, "questions.json"), os.path.join(args.emb_dir, "q_emb.npy")
    labels = json.load(open(lab_f, encoding="utf-8")); known = set(labels)
    questions = json.load(open(q_f, encoding="utf-8")); knownq = set(questions)
    new_l = sorted({s for r in recs for s in r["ent_labels"] if s not in known})
    new_q = [r["question"] for r in recs if r["question"] not in knownq]
    new_q = list(dict.fromkeys(new_q))
    print("new labels", len(new_l), "new questions", len(new_q))
    model = load_encoder(args.model, "cuda" if torch.cuda.is_available() else "cpu")
    from embed_cache import clean
    if new_l:
        e = encode(model, [clean(s) for s in new_l], 512)
        np.save(emb_f, np.concatenate([np.load(emb_f), e], 0)); json.dump(labels + new_l, open(lab_f, "w", encoding="utf-8"))
    if new_q:
        e = encode(model, new_q, 256)
        np.save(qemb_f, np.concatenate([np.load(qemb_f), e], 0)); json.dump(questions + new_q, open(q_f, "w", encoding="utf-8"))
    print("done")


if __name__ == "__main__":
    main()
