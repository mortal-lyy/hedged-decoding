# -*- coding: utf-8 -*-
"""Build the processed ogbl-wikikg2 directory that the GTSQA benchmark code expects.

Faithful port of synth-kgqa/notebooks/preprocess_wikikg2.ipynb (Graphcore), without the `ogb` package:
the raw split files are read directly from the extracted wikikg-v2.zip.

Inputs (downloaded on the local machine, see server/README_SERVER.md):
  --raw-dir/wikikg-v2.zip             http://snap.stanford.edu/ogb/data/linkproppred/wikikg-v2.zip
  --raw-dir/wikikg90mv2_mapping.zip   http://snap.stanford.edu/ogb/data/lsc/mapping/wikikg90mv2_mapping.zip
Output (--out-dir): edge_ids.npy (2 x E), relation_types.npy, node_labels.npy, node_ids.npy,
  node_descriptions.npy, relation_labels.npy, relation_ids.npy

Steps, as in the notebook: fuse train/valid/test edges; attach labels and descriptions from the WikiKG90Mv2
mapping; drop nodes without label or description and relations without label; re-index.

python build_wikikg2.py --raw-dir $SCSA_WORK/data/ogbl_wikikg2_raw --out-dir $SCSA_WORK/data/ogbl_wikikg2
Peak memory is a few GB (17M edges, 2.5M nodes).
"""
import argparse, glob, os, zipfile
import numpy as np
import pandas as pd


def extract(zip_path, dst):
    if not os.path.isdir(dst) or not os.listdir(dst):
        os.makedirs(dst, exist_ok=True)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(dst)
    return dst


def find_one(root, pattern):
    hits = glob.glob(os.path.join(root, "**", pattern), recursive=True)
    if not hits:
        raise FileNotFoundError(f"{pattern} not found under {root}")
    return sorted(hits, key=len)[0]


def load_split(path):
    """OGB stores each split as a torch-saved dict {'head','relation','tail', ...} (split/time/{train,valid,test}.pt)."""
    import torch
    d = torch.load(path, weights_only=False)
    return {k: np.asarray(v) for k, v in d.items() if k in ("head", "relation", "tail")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True); ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    kg_root = extract(os.path.join(args.raw_dir, "wikikg-v2.zip"), os.path.join(args.raw_dir, "wikikg-v2"))
    map_root = extract(os.path.join(args.raw_dir, "wikikg90mv2_mapping.zip"), os.path.join(args.raw_dir, "wikikg90mv2_mapping"))

    # fuse all splits (notebook: concatenate over dataset.get_edge_split().values(), i.e. train, valid, test)
    heads, tails, rels = [], [], []
    for name in ("train", "valid", "test"):
        sp = load_split(find_one(kg_root, f"{name}.pt"))
        heads.append(sp["head"]); tails.append(sp["tail"]); rels.append(sp["relation"])
        print(name, len(sp["head"]), flush=True)
    heads = np.concatenate(heads); tails = np.concatenate(tails); relations = np.concatenate(rels)
    edge_ids = np.stack([heads, tails], axis=1).T
    print("fused edges", edge_ids.shape, flush=True)

    df_nodes2 = pd.read_csv(find_one(kg_root, "nodeidx2entityid.csv.gz"))
    df_rel2 = pd.read_csv(find_one(kg_root, "reltype2relid.csv.gz"))
    df_nodes90 = pd.read_csv(find_one(map_root, "entity.csv"))
    df_rel90 = pd.read_csv(find_one(map_root, "relation.csv"))
    df_node2_label = pd.merge(df_nodes2, df_nodes90, left_on="entity id", right_on="entity", how="left")
    df_rel2_label = pd.merge(df_rel2, df_rel90, left_on="rel id", right_on="relation", how="left")
    assert len(df_node2_label) == len(df_nodes2) and len(df_rel2_label) == len(df_rel2), "mapping merge changed row count"

    rm_label = np.array([0 if isinstance(l, str) else 1 for l in df_node2_label["title"].values])
    rm_desc = np.array([0 if isinstance(l, str) else 1 for l in df_node2_label["desc"].values])
    no_label_or_desc = np.nonzero(rm_label | rm_desc)[0]
    subgraph_nodes = np.arange(len(df_node2_label))
    keep_nodes = np.delete(subgraph_nodes, no_label_or_desc)

    rm_rel = np.array([0 if isinstance(l, str) else 1 for l in df_rel2_label["title"].values])
    no_rel_label = np.nonzero(rm_rel)[0]
    subgraph_relations = np.sort(np.unique(relations))
    keep_rels = np.delete(subgraph_relations, no_rel_label)

    edge_idx = np.nonzero(np.isin(edge_ids[0], keep_nodes) & np.isin(edge_ids[1], keep_nodes) & np.isin(relations, keep_rels))[0]
    node_labels = df_node2_label["title"][keep_nodes].values
    node_desc = df_node2_label["desc"][keep_nodes].values
    node_ids = df_node2_label["entity"][keep_nodes].values
    relation_labels = df_rel2_label["title"][keep_rels].values
    relation_ids = df_rel2_label["relation"][keep_rels].values

    f_edges = edge_ids[:, edge_idx]; f_rel = relations[edge_idx]
    g2s = np.zeros(len(subgraph_nodes), dtype=np.int64); g2s[keep_nodes] = np.arange(len(keep_nodes))
    f_edges = g2s[f_edges]
    r2s = np.zeros(len(subgraph_relations), dtype=np.int64); r2s[keep_rels] = np.arange(len(keep_rels))
    f_rel = r2s[f_rel]

    rng = np.random.default_rng(0)
    for idx in rng.choice(f_edges.shape[1], 5):
        print(f"  {node_labels[f_edges[0, idx]]} ({node_ids[f_edges[0, idx]]}) - {relation_labels[f_rel[idx]]} "
              f"({relation_ids[f_rel[idx]]}) - {node_labels[f_edges[1, idx]]} ({node_ids[f_edges[1, idx]]})")

    os.makedirs(args.out_dir, exist_ok=True)
    np.save(os.path.join(args.out_dir, "edge_ids.npy"), f_edges)
    np.save(os.path.join(args.out_dir, "relation_types.npy"), f_rel)
    np.save(os.path.join(args.out_dir, "node_labels.npy"), node_labels)
    np.save(os.path.join(args.out_dir, "node_ids.npy"), node_ids)
    np.save(os.path.join(args.out_dir, "node_descriptions.npy"), node_desc)
    np.save(os.path.join(args.out_dir, "relation_labels.npy"), relation_labels)
    np.save(os.path.join(args.out_dir, "relation_ids.npy"), relation_ids)
    print(f"nodes {len(node_ids)} relations {len(relation_ids)} edges {f_edges.shape[1]} -> {args.out_dir}")


if __name__ == "__main__":
    main()
