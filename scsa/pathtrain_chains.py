# -*- coding: utf-8 -*-
"""E12a: reference chains and decoder-mined competing chains for path-level scorer training.

For every question (with reference evidence and seeds):
  reference chains : for each answer, cheapest seed->answer paths inside the reference-triple subgraph (depth <= 5),
                     union over seeds; fallback = all reference triples as one chain
  competing chains : (i) chains of the m cheapest non-answer candidates of the hedged decoder (Hyps, D=3)
                     (ii) the decoder's cheapest chain to a true answer when it is not made of reference triples
                          ("right answer, wrong route")
                     (iii) cheapest candidate under n_sig wrong relation-path signatures
python pathtrain_chains.py --pkl shard.pkl --scores scores_shard.pkl --out chains_shard.pkl --workers 8
"""
import argparse, pickle, time, concurrent.futures as cf
from collections import defaultdict
import numpy as np
from assemble import bounded_dijkstra, path_triples, EPS
from vhd import Hyps

_G = {}


def init(pkl, scores):
    _G["recs"] = {r["id"]: r for r in pickle.load(open(pkl, "rb"))}
    _G["scores"] = pickle.load(open(scores, "rb"))


def ref_chains(rec, s, max_depth=5, max_answers=5):
    gold = np.nonzero(rec["gold_mask"])[0]; n = len(rec["ent_labels"])
    w = -np.log(s + EPS); adj = [[] for _ in range(n)]
    h, t = rec["h"], rec["t"]
    for i in gold:
        adj[h[i]].append((t[i], int(i), w[i])); adj[t[i]].append((h[i], int(i), w[i]))
    chains, seen = [], set()
    for a in rec["answer_ids"][:max_answers]:
        tr, ok = [], False
        for sd in rec["seed_ids"]:
            oc, par = bounded_dijkstra(adj, sd, max_depth, n)
            if a in oc and oc[a][1] > 0:
                ok = True
                for i in path_triples(par, a, oc[a][1]):
                    if i not in tr: tr.append(int(i))
        if ok and tuple(sorted(tr)) not in seen:
            seen.add(tuple(sorted(tr))); chains.append(tr)
    fallback = False
    if not chains:
        chains = [[int(i) for i in gold]]; fallback = True
    return chains, fallback


def work(qid, m_neg=10, n_sig_neg=5, D=3):
    rec = _G["recs"][qid]; s = _G["scores"][qid]
    ans = set(rec["answer_ids"]); gold = set(np.nonzero(rec["gold_mask"])[0].tolist())
    ref, fallback = ref_chains(rec, s)
    refsets = {frozenset(c) for c in ref}
    H = Hyps(rec, s, D=D)
    neg, negsets = [], set()

    def add(ch):
        if not ch: return False
        fs = frozenset(ch)
        if fs in refsets or fs in negsets or fs <= gold: return False
        negsets.add(fs); neg.append([int(i) for i in ch]); return True

    for v in H.ranked:
        if v in ans: continue
        add(H.chain(v))
        if len(neg) >= m_neg: break
    wrong_route = 0
    for a in ans:
        if a in H.info and add(H.chain(a)): wrong_route += 1
    ans_sigs = {H.sig[a] for a in ans if a in H.sig}; cnt = 0
    for g in H.sig_order:
        if g in ans_sigs: continue
        v = H.groups[g][0]
        if v in ans: continue
        if add(H.chain(v)): cnt += 1
        if cnt >= n_sig_neg: break
    top10 = any(v in ans for v in H.ranked[:10])
    return qid, {"ref": ref, "neg": neg, "wrong_route": wrong_route, "ans_top10": top10, "ref_is_fallback": fallback}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--scores", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--m-neg", type=int, default=10); ap.add_argument("--n-sig-neg", type=int, default=5)
    args = ap.parse_args()
    recs = pickle.load(open(args.pkl, "rb")); scores = pickle.load(open(args.scores, "rb"))
    ids = [r["id"] for r in recs if r["gold_mask"].sum() > 0 and r["seed_ids"] and r["id"] in scores and len(scores[r["id"]]) > 0]
    del recs, scores
    out = {}; t0 = time.time()
    with cf.ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.pkl, args.scores)) as ex:
        for i, (qid, res) in enumerate(ex.map(work, ids, chunksize=16)):
            out[qid] = res
            if i % 500 == 0: print(f"{i}/{len(ids)} {time.time()-t0:.0f}s", flush=True)
    pickle.dump(out, open(args.out, "wb"), protocol=4)
    nref = np.mean([len(v["ref"]) for v in out.values()]); nneg = np.mean([len(v["neg"]) for v in out.values()])
    fb = np.mean([v["ref_is_fallback"] for v in out.values()]); wr = np.mean([v["wrong_route"] > 0 for v in out.values()])
    t10 = np.mean([v["ans_top10"] for v in out.values()])
    print(f"{args.out}: {len(out)} questions | ref chains/q {nref:.2f} (fallback {fb:.3f}) | neg chains/q {nneg:.1f} | wrong-route neg present {wr:.3f} | answer in path-cost top-10 {t10:.3f} | {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
