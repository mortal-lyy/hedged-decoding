# -*- coding: utf-8 -*-
"""V3.3: cost-accuracy Pareto over existing reader runs.

Collects every reader result JSON, groups by (corpus, reader, method, budget), reports mean EM and mean tokens per
question, and marks the Pareto frontier (higher EM, fewer tokens) within each corpus x reader.

python p12_pareto.py
"""
import glob, json, os, pickle, re
from collections import defaultdict
import numpy as np

ROOT = r"D:\scsa_work\runs"
PATTERNS = [
    (re.compile(r"^readerD_(\w+)_(\d+)_s(\d+)\.json$"), "gtsqa", "deepseek"),
    (re.compile(r"^readerD_(\w+)_(\d+)_r\d\.json$"), "gtsqa", "deepseek"),
    (re.compile(r"^readerQ_(\w+)_(\d+)\.json$"), "gtsqa", "qwen"),
    (re.compile(r"^reader_cwq_(\w+)_(\d+)\.json$"), "cwq", "deepseek"),
    (re.compile(r"^readerQ_cwq_(\w+)_(\d+)\.json$"), "cwq", "qwen"),
    (re.compile(r"^reader_webqsp_(\w+)_(\d+)_all\.json$"), "webqsp", "deepseek"),
    (re.compile(r"^readerD_(\w+)_(\d+)_(cwq|webqsp)\.json$"), None, "deepseek"),
]
PROC = r"D:\scsa_work\data\proc"
GOLD = {}


def gold_of(corpus):
    if corpus not in GOLD:
        p = {"gtsqa": "test.pkl", "cwq": "cwq_test.pkl", "webqsp": "webqsp_test.pkl"}[corpus]
        recs = pickle.load(open(os.path.join(PROC, p), "rb"))
        GOLD[corpus] = set(int(r["id"]) for r in recs
                           if np.asarray(r.get("gold_mask", np.zeros(0))).sum() > 0)
    return GOLD[corpus]


def load(p, corpus):
    d = json.load(open(p))
    keep = gold_of(corpus)
    ems, toks = [], []
    for k, v in d.items():
        if not isinstance(v, dict) or "em" not in v or int(k) not in keep: continue
        ems.append(1.0 if v["em"] else 0.0); toks.append(float(v.get("tokens", 0) or 0))
    return (float(np.mean(ems)) if ems else float("nan"), float(np.mean(toks)) if toks else float("nan"), len(ems))


def main():
    acc = defaultdict(lambda: defaultdict(list))
    for p in glob.glob(os.path.join(ROOT, "reader*.json")):
        b = os.path.basename(p)
        for rx, corpus, reader in PATTERNS:
            m = rx.match(b)
            if not m: continue
            method, K = m.group(1), int(m.group(2))
            if corpus is None: corpus = m.group(3)
            em, tok, n = load(p, corpus)
            if np.isnan(em): continue
            acc[(corpus, reader, method, K)]["em"].append(em)
            acc[(corpus, reader, method, K)]["tok"].append(tok)
            acc[(corpus, reader, method, K)]["n"].append(n)
            break
    rows = []
    for (corpus, reader, method, K), d in acc.items():
        rows.append(dict(corpus=corpus, reader=reader, method=method, K=K,
                         em=float(np.mean(d["em"])), tokens=float(np.mean(d["tok"])), runs=len(d["em"]), n=int(np.mean(d["n"]))))
    rows.sort(key=lambda r: (r["corpus"], r["reader"], -r["em"]))
    fronts = {}
    for key in {(r["corpus"], r["reader"]) for r in rows}:
        sub = [r for r in rows if (r["corpus"], r["reader"]) == key]
        fr = []
        for r in sub:
            dominated = any((o["em"] >= r["em"] and o["tokens"] <= r["tokens"]) and (o["em"] > r["em"] or o["tokens"] < r["tokens"]) for o in sub)
            r["pareto"] = not dominated
            if not dominated: fr.append(r)
        fronts["|".join(key)] = [dict(method=r["method"], K=r["K"], em=r["em"], tokens=r["tokens"]) for r in sorted(fr, key=lambda x: x["tokens"])]
    out = dict(rows=rows, frontier=fronts)
    json.dump(out, open(os.path.join(ROOT, "ext", "p12_pareto.json"), "w"), indent=1)
    for corpus, reader in sorted({(r["corpus"], r["reader"]) for r in rows}):
        print(f"\n== {corpus} / {reader}")
        for r in [x for x in rows if (x["corpus"], x["reader"]) == (corpus, reader)]:
            mark = "*" if r["pareto"] else " "
            print(f" {mark} {r['method']:6s} K={r['K']:3d} EM={r['em']:.3f} tok={r['tokens']:7.0f} runs={r['runs']}")
    print("\nfrontiers:", json.dumps(fronts, indent=1))
    print("saved", os.path.join(ROOT, "ext", "p12_pareto.json"))


if __name__ == "__main__":
    main()
