"""Convert our GTSQA records into the official GNN-RAG (ReaRev) data format and patch a copy of their code for
natural-language relation labels.

python gnnrag_convert.py --train-pkls shard pkls --val val.pkl --test test.pkl --max-train 3000 --out-dir D:/scsa_work/data/gnnrag_gtsqa
"""
import argparse, json, os, pickle, re, shutil
ID_SUFFIX = re.compile(r"\s*\((?:Q|P)\d+\)\s*$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-pkls", nargs="+", required=True); ap.add_argument("--val", required=True); ap.add_argument("--test", required=True)
    ap.add_argument("--max-train", type=int, default=3000); ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    entities, relations, words = {}, {}, {}

    def add_ent(s):
        if s not in entities:
            entities[s] = len(entities)

    def add_rel(s):
        if s not in relations:
            relations[s] = len(relations)

    def write_split(recs, name):
        n = 0
        with open(os.path.join(args.out_dir, f"{name}.json"), "w", encoding="utf-8") as f:
            for r in recs:
                if not r["seed_ids"] or not r["answer_ids"] or len(r["h"]) == 0:
                    continue
                for s in r["ent_labels"]:
                    add_ent(s)
                for s in r["rel_labels"]:
                    add_rel(s)
                for w in r["question"].split(" "):
                    words.setdefault(w, len(words))
                # integer-id encoding (memory-light): the official loader accepts global int ids for tuples/entities via its
                # fallback branches, and *_cid keys for seeds/answers.
                g = [entities[s] for s in r["ent_labels"]]
                rr_ = [relations[s] for s in r["rel_labels"]]
                tuples = [[g[h], rr_[rel], g[t]] for h, rel, t in zip(r["h"].tolist(), r["r"].tolist(), r["t"].tolist())]
                line = {"id": str(r["id"]), "question": r["question"],
                        "entities_cid": [g[i] for i in r["seed_ids"]], "entities": [{"text": r["ent_labels"][i]} for i in r["seed_ids"]],
                        "subgraph": {"tuples": tuples, "entities": sorted(set(g))},
                        "answers_cid": [g[a] for a in r["answer_ids"]],
                        "answers": [{"kb_id": r["ent_labels"][a], "text": r["ent_labels"][a]} for a in r["answer_ids"]]}
                f.write(json.dumps(line, ensure_ascii=False) + "\n"); n += 1
        print(name, n, "questions", flush=True)

    train = []
    for p in args.train_pkls:
        train.extend(pickle.load(open(p, "rb")))
        if len(train) >= args.max_train:
            break
    train = train[: args.max_train]
    write_split(train, "train")
    write_split(pickle.load(open(args.val, "rb")), "dev")
    write_split(pickle.load(open(args.test, "rb")), "test")
    for fname, d in (("entities.txt", entities), ("relations.txt", relations), ("vocab.txt", words)):
        with open(os.path.join(args.out_dir, fname), "w", encoding="utf-8") as f:
            for k in sorted(d, key=d.get):
                f.write(k + "\n")
    print("entities", len(entities), "relations", len(relations), "words", len(words))
    # patch a copy of the official code so relation words come from natural-language labels
    src = r"D:\scsa_work\repos\GNN-RAG-main\gnn"; dst = r"D:\scsa_work\repos\GNN-RAG-main\gnn_gtsqa"
    if not os.path.exists(dst):
        shutil.copytree(src, dst)
    p = os.path.join(dst, "dataset_load.py")
    code = open(p, encoding="utf-8").read()
    old = "        if 'metaqa' in self.data_file:"
    new = ("        if 'gnnrag_gtsqa' in self.data_file:\n"
           "            import re as _re\n"
           "            for rel in self.relation2id:\n"
           "                words = _re.sub(r'\\s*\\((?:Q|P)\\d+\\)\\s*$', '', rel).strip().split(' ')\n"
           "                max_rel_words = max(len(words), max_rel_words)\n"
           "                rel_words.append(words)\n"
           "        elif 'metaqa' in self.data_file:")
    if old in code and "gnnrag_gtsqa" not in code:
        code = code.replace(old, new); open(p, "w", encoding="utf-8").write(code); print("patched build_rel_words for natural-language relations")
    # transformers>=5 compatibility: encode_plus pad_to_max_length deprecated -> padding
    code = open(p, encoding="utf-8").read()
    if "pad_to_max_length=True" in code:
        code = code.replace("pad_to_max_length=True", "padding='max_length'"); open(p, "w", encoding="utf-8").write(code); print("patched tokenizer padding arg")


if __name__ == "__main__":
    main()
