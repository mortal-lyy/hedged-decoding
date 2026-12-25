# -*- coding: utf-8 -*-
"""E12 diagnostics for one or more scorers on the same test set:
  top-K / Star / ECD recall (from saved selections), forced-answer ceiling (Star D=3 with the true answer forced into the
  candidate list), path-cost candidate hit@k, per-structure-class recall.
python pathtrain_eval.py --pkl test.pkl --scores base=s0.pkl chain=s1.pkl --sels base=sel0.pkl chain=sel1.pkl --out diag.json
"""
import argparse, json, pickle, time, concurrent.futures as cf
from collections import defaultdict
import numpy as np
from assemble import fill, evaluate
from vhd import Hyps

_G = {}
KS = (25, 50, 100)


def cls(r):
    d = r["sketch"]["seed_depths"]; n = len(r["seed_ids"])
    if n == 1: return "1seed_d1" if d[0] <= 1 else ("1seed_chain_d2" if d[0] == 2 else "1seed_chain_d3")
    if n == 2: return "2seed_maxd1" if max(d) <= 1 else "2seed_maxd2"
    return "3+seed"


def init(pkl, scores):
    _G["recs"] = {r["id"]: r for r in pickle.load(open(pkl, "rb"))}
    _G["scores"] = {name: pickle.load(open(p, "rb")) for name, p in scores}


def work(qid):
    rec = _G["recs"][qid]; ans = set(rec["answer_ids"]); res = {}
    for name, sc in _G["scores"].items():
        s = sc[qid]; H = Hyps(rec, s, D=3)
        hits = {k: any(v in ans for v in H.ranked[:k]) for k in (1, 5, 10, 20, 100)}
        forced = [a for a in rec["answer_ids"] if a in H.info]
        cands = forced + [v for v in H.ranked if v not in ans][: max(0, 3 - len(forced))]
        order, seen = [], set()
        for v in cands:
            ch = H.chain(v)
            if ch:
                for t in ch:
                    if t not in seen: seen.add(t); order.append(t)
        ceil = {K: evaluate(rec, fill(order, s, K), K)["recall"] for K in KS}
        res[name] = {"hit": hits, "ceil": ceil, "ans_reach": bool(forced)}
    return qid, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--scores", nargs="+", required=True); ap.add_argument("--sels", nargs="+", default=[])
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    scores = [tuple(x.split("=", 1)) for x in args.scores]; sels = {k: pickle.load(open(p, "rb")) for k, p in (x.split("=", 1) for x in args.sels)}
    recs = [r for r in pickle.load(open(args.pkl, "rb")) if r["gold_mask"].sum() > 0 and r["seed_ids"]]
    byid = {r["id"]: r for r in recs}; t0 = time.time(); out = {}
    with cf.ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.pkl, scores)) as ex:
        for i, (qid, res) in enumerate(ex.map(work, [r["id"] for r in recs], chunksize=8)):
            out[qid] = res
            if i % 400 == 0: print(f"{i}/{len(recs)} {time.time()-t0:.0f}s", flush=True)
    splits = ["ALL", "in_distribution", "unseen_relation_type", "unseen_graph_type"]
    summary = {}
    for name, _ in scores:
        print(f"== scorer {name}")
        for tt in splits:
            ids = [q for q in out if tt == "ALL" or tt in byid[q]["test_type"]]
            row = {"n": len(ids), "hit": {k: float(np.mean([out[q][name]["hit"][k] for q in ids])) for k in (1, 5, 10, 20, 100)},
                   "ceiling": {K: float(np.mean([out[q][name]["ceil"][K] for q in ids])) for K in KS},
                   "ans_reachable_D3": float(np.mean([out[q][name]["ans_reach"] for q in ids]))}
            if name in sels:
                for st in ("topk", "star", "ecd", "mix"):
                    if all((st, 50) in sels[name].get(q, {}) for q in ids[:5]):
                        row[st] = {K: float(np.mean([evaluate(byid[q], sels[name][q][(st, K)], K)["recall"] for q in ids])) for K in KS}
            summary[f"{name}|{tt}"] = row
            print(f"  {tt:20s} n={len(ids):4d} cand-hit@1/5/10/100 " + "/".join(f"{row['hit'][k]:.3f}" for k in (1, 5, 10, 100)) +
                  f" | ceiling@25/50/100 " + "/".join(f"{row['ceiling'][K]:.3f}" for K in KS) +
                  (" | topk " + "/".join(f"{row['topk'][K]:.3f}" for K in KS) + " | star " + "/".join(f"{row['star'][K]:.3f}" for K in KS) + " | ecd " + "/".join(f"{row['ecd'][K]:.3f}" for K in KS) if "star" in row else ""))
        if name in sels:
            byc = defaultdict(list)
            for q in out: byc[cls(byid[q])].append(q)
            summary[f"{name}|class"] = {}
            for c in sorted(byc):
                ids = byc[c]
                d = {st: float(np.mean([evaluate(byid[q], sels[name][q][(st, 50)], 50)["recall"] for q in ids])) for st in ("topk", "star", "ecd")}
                d["ceiling"] = float(np.mean([out[q][name]["ceil"][50] for q in ids])); d["hit5"] = float(np.mean([out[q][name]["hit"][5] for q in ids])); d["n"] = len(ids)
                summary[f"{name}|class"][c] = d
                print(f"  class {c:16s} n={len(ids):4d} topk {d['topk']:.3f} star {d['star']:.3f} ecd {d['ecd']:.3f} ceiling {d['ceiling']:.3f} hit@5 {d['hit5']:.3f}")
    json.dump(summary, open(args.out, "w"), indent=1)
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
