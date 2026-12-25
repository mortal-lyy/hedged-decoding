# -*- coding: utf-8 -*-
"""Create a patched copy of the OFFICIAL GNN-RAG gnn/ code for the server run (B1). Every change is listed here and
printed, so the deviation from the released code is fully documented:

  P1 parsing.py     : drop the two lines that reference the undefined create_parser_nutrea (the released file crashes on import).
  P2 dataset_load.py: relation words for natural-language relation labels ("screenwriter (P58)"): strip the id suffix and
                      split on spaces. Only active when the data folder name contains 'gnnrag_gtsqa'. Freebase-style
                      relations (CWQ / WebQSP) keep the official branch.
  P3 dataset_load.py: tokenizer.encode_plus(..., pad_to_max_length=True) -> tokenizer(..., padding='max_length')
                      (argument removed in current transformers; same output).
  P4 dataset_load.py: dense per-split arrays int64/float64 -> int32/float32. Values are unchanged: ids fit in int32 and
                      the model casts every array to LongTensor / FloatTensor (float32) before use. Halves host memory
                      (GTSQA train: 33.8 GiB -> 16.9 GiB).
The question encoder stays the official sentence-transformers/all-MiniLM-L6-v2 (the local Windows copy had swapped it
for bge-small; that swap is NOT applied here).

python patch_official.py --src $REPOS/GNN-RAG-main/gnn --dst $REPOS/GNN-RAG-main/gnn_srv
"""
import argparse, os, re, shutil

ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--dst", required=True)
a = ap.parse_args()
if os.path.exists(a.dst): shutil.rmtree(a.dst)
shutil.copytree(a.src, a.dst, ignore=shutil.ignore_patterns("checkpoint", "__pycache__", "data"))


def edit(rel, fn):
    p = os.path.join(a.dst, rel); s = open(p, encoding="utf-8").read(); t = fn(s)
    assert t != s, f"patch had no effect on {rel}"
    open(p, "w", encoding="utf-8").write(t)


def p1(s):
    t = s.replace('    parser_nutrea = subparsers.add_parser("NuTrea")\n    create_parser_nutrea(parser_nutrea)\n', "")
    print("P1 parsing.py: removed NuTrea parser lines"); return t


def p234(s):
    old = "        if 'metaqa' in self.data_file:"
    new = ("        if 'gnnrag_gtsqa' in self.data_file:\n"
           "            import re as _re\n"
           "            for rel in self.relation2id:\n"
           "                words = _re.sub(r'\\s*\\((?:Q|P)\\d+\\)\\s*$', '', rel).strip().split(' ')\n"
           "                max_rel_words = max(len(words), max_rel_words)\n"
           "                rel_words.append(words)\n"
           "        elif 'metaqa' in self.data_file:")
    assert s.count(old) == 1; s = s.replace(old, new); print("P2 dataset_load.py: natural-language relation words branch")
    n = s.count("pad_to_max_length=True"); assert n >= 3
    s = s.replace("self.tokenizer.encode_plus(", "self.tokenizer(").replace("tokenizer.encode_plus(", "tokenizer(").replace("pad_to_max_length=True", "padding='max_length'")
    print(f"P3 dataset_load.py: {n} tokenizer calls use padding='max_length'")
    pat = re.compile(r"(self\.(candidate_entities|kb_fact_rels|query_entities|seed_distribution|answer_dists) = np\.(?:full|zeros)\(.*?), dtype=(int|float)\)")
    hits = pat.findall(s); assert len(hits) == 5, hits
    s = pat.sub(lambda m: f"{m.group(1)}, dtype=np.{'int32' if m.group(3) == 'int' else 'float32'})", s)
    print("P4 dataset_load.py: 5 dense arrays -> int32 / float32:", [h[1] for h in hits]); return s


edit("parsing.py", p1); edit("dataset_load.py", p234)
print("patched copy at", a.dst)
