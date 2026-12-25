# -*- coding: utf-8 -*-
"""Smoke-test helper: build a MOCK processed-KG directory from the first N rows of the GTSQA test parquet so that the
server scripts (make_scores_pkl.py, s1_bigraph.py, adapters) can be exercised on a machine without ogbl-wikikg2.
Not for experiments.
python make_mock_kg.py --parquet test.parquet --n 20 --out mock_kg
"""
import argparse, os, re
import numpy as np
import pyarrow.parquet as pq

QID = re.compile(r"^(.*?)\s*\((Q\d+)\)\s*$"); PID = re.compile(r"^(.*?)\s*\((P\d+)\)\s*$")
ap = argparse.ArgumentParser(); ap.add_argument("--parquet", required=True); ap.add_argument("--n", type=int, default=20); ap.add_argument("--out", required=True)
a = ap.parse_args()
ent, rel, edges = {}, {}, set()
rows = next(pq.ParquetFile(a.parquet).iter_batches(batch_size=a.n)).to_pylist()
for row in rows:
    for hs, rs, ts in row["graph"]:
        mh, mr, mt = QID.match(hs), PID.match(rs), QID.match(ts)
        if not (mh and mr and mt): continue
        for m in (mh, mt): ent.setdefault(m.group(2), m.group(1))
        rel.setdefault(mr.group(2), mr.group(1))
        edges.add((mh.group(2), mr.group(2), mt.group(2)))
eid = {q: i for i, q in enumerate(ent)}; rid = {p: i for i, p in enumerate(rel)}
E = np.array([[eid[h], eid[t]] for h, _, t in edges], dtype=np.int64).T; R = np.array([rid[r] for _, r, _ in edges], dtype=np.int64)
os.makedirs(a.out, exist_ok=True)
np.save(os.path.join(a.out, "edge_ids.npy"), E); np.save(os.path.join(a.out, "relation_types.npy"), R)
np.save(os.path.join(a.out, "node_ids.npy"), np.array(list(ent), dtype=object)); np.save(os.path.join(a.out, "node_labels.npy"), np.array(list(ent.values()), dtype=object))
np.save(os.path.join(a.out, "node_descriptions.npy"), np.array(["" for _ in ent], dtype=object))
np.save(os.path.join(a.out, "relation_ids.npy"), np.array(list(rel), dtype=object)); np.save(os.path.join(a.out, "relation_labels.npy"), np.array(list(rel.values()), dtype=object))
print("mock KG:", len(ent), "nodes", len(rel), "relations", E.shape[1], "edges ->", a.out)
