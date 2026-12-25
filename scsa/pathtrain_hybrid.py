# -*- coding: utf-8 -*-
"""E12 follow-up: does better candidate identification from the chain-trained scorer translate into recall if the base scorer
keeps providing the paths and the top-K fill?  Hybrid Star decoder: candidates ranked by path cost under scorer A (chain-trained),
paths (seed->candidate) and fill from scorer B (base).  Compared with pure A and pure B.
python pathtrain_hybrid.py --pkl test.pkl --base scores_base.pkl --alt name=scores.pkl ... --out hybrid.json"""
import argparse, json, pickle, time, concurrent.futures as cf
from collections import defaultdict
import numpy as np
from assemble import fill, evaluate
from vhd import Hyps

_G = {}
KS = (25, 50, 100)


def init(pkl, base, alts):
    _G["recs"] = {r["id"]: r for r in pickle.load(open(pkl, "rb"))}
    _G["base"] = pickle.load(open(base, "rb"))
    _G["alts"] = {n: pickle.load(open(p, "rb")) for n, p in alts}


def decode(Hc, Hp, s_fill, m):
    order, seen = [], set()
    for v in Hc.ranked[:m]:
        ch = Hp.chain(v)
        if ch:
            for t in ch:
                if t not in seen: seen.add(t); order.append(t)
    return {K: fill(order, s_fill, K) for K in KS}


def work(qid):
    rec = _G["recs"][qid]; sb = _G["base"][qid]; Hb = Hyps(rec, sb, D=3); res = {}
    for m in (3, 5):
        sel = decode(Hb, Hb, sb, m); res[f"base|m{m}"] = {K: evaluate(rec, sel[K], K)["recall"] for K in KS}
    for name, sc in _G["alts"].items():
        sa = sc[qid]; Ha = Hyps(rec, sa, D=3)
        for m in (3, 5):
            sel = decode(Ha, Ha, sa, m); res[f"{name}|m{m}"] = {K: evaluate(rec, sel[K], K)["recall"] for K in KS}
            sel = decode(Ha, Hb, sb, m); res[f"hybrid_{name}|m{m}"] = {K: evaluate(rec, sel[K], K)["recall"] for K in KS}
    return qid, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--base", required=True); ap.add_argument("--alt", nargs="+", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    alts = [tuple(x.split("=", 1)) for x in args.alt]
    recs = [r for r in pickle.load(open(args.pkl, "rb")) if r["gold_mask"].sum() > 0 and r["seed_ids"]]; byid = {r["id"]: r for r in recs}
    out = {}; t0 = time.time()
    with cf.ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.pkl, args.base, alts)) as ex:
        for i, (qid, res) in enumerate(ex.map(work, [r["id"] for r in recs], chunksize=8)):
            out[qid] = res
            if i % 400 == 0: print(f"{i}/{len(recs)} {time.time()-t0:.0f}s", flush=True)
    summary = {}
    settings = list(next(iter(out.values())).keys())
    for tt in ("ALL", "unseen_graph_type"):
        ids = [q for q in out if tt == "ALL" or tt in byid[q]["test_type"]]
        print(f"== {tt} n={len(ids)}")
        for st in settings:
            v = {K: float(np.mean([out[q][st][K] for q in ids])) for K in KS}; summary[f"{st}|{tt}"] = v
            print(f"  {st:22s} " + "/".join(f"{v[K]:.3f}" for K in KS))
    json.dump(summary, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
