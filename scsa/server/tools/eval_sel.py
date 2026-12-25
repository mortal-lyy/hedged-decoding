# -*- coding: utf-8 -*-
"""Unified evaluation of any baseline selection file under the paper's protocol.

Every baseline adapter writes  sel[qid][(strategy, K)] = [triple indices of the question's candidate graph].
This script reports, on the questions that have reference evidence, for each (strategy, K):
  recall / precision / answer recall (assemble.evaluate), mean number of selected triples,
  and a paired bootstrap against a reference selection (default: plain top-K from --scores).
It also writes "<strategy>_fill" variants on request: the baseline's own selection topped up to K with the highest
scoring triples of our scorer, which is the protocol used for the path-returning baselines in the paper.

python eval_sel.py --pkl $P/test.pkl --sel a.pkl --strategies gret gnnrag_off --ks 25 50 100 \
       --scores $R/scores_full_gte_test_s42.pkl [--fill] [--ref-sel b.pkl --ref-strategy lhd] --out metrics.json
"""
import argparse, json, pickle
from collections import defaultdict
import numpy as np

from assemble import evaluate


def boot(d, n=4000, seed=0):
    d = np.asarray(d, dtype=float)
    if len(d) == 0:
        return dict(n=0, diff=float("nan"), lo=float("nan"), hi=float("nan"), p=1.0)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return dict(n=int(len(d)), diff=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), p=float(min(1.0, p)))


def topped_up(sel, scores, K):
    out = list(dict.fromkeys(int(i) for i in sel))[:K]; seen = set(out)
    if len(out) < K and scores is not None:
        for i in np.argsort(-np.asarray(scores)):
            if len(out) >= K: break
            if int(i) not in seen:
                out.append(int(i)); seen.add(int(i))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--sel", required=True)
    ap.add_argument("--strategies", nargs="+", required=True); ap.add_argument("--ks", nargs="+", type=int, default=[25, 50, 100])
    ap.add_argument("--scores", default=None); ap.add_argument("--fill", action="store_true")
    ap.add_argument("--ref-sel", default=None); ap.add_argument("--ref-strategy", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    recs = [r for r in pickle.load(open(args.pkl, "rb")) if r["gold_mask"].sum() > 0]
    sel = pickle.load(open(args.sel, "rb"))
    scores = pickle.load(open(args.scores, "rb")) if args.scores else {}
    ref = pickle.load(open(args.ref_sel, "rb")) if args.ref_sel else None

    per = defaultdict(dict)   # (name, K) -> qid -> recall
    agg = defaultdict(lambda: defaultdict(list))
    missing = defaultdict(int)
    for rec in recs:
        qid = rec["id"]; s = scores.get(qid)
        for K in args.ks:
            cands = {}
            for st in args.strategies:
                got = sel.get(qid, {}).get((st, K))
                if got is None:
                    missing[st] += 1; got = []
                got = [int(i) for i in got][:K]
                cands[st] = got
                if args.fill:
                    cands[st + "_fill"] = topped_up(got, s, K)
            if s is not None:
                cands["__topk"] = [int(i) for i in np.argsort(-np.asarray(s))[:K]]
            if ref is not None:
                cands["__ref"] = [int(i) for i in ref.get(qid, {}).get((args.ref_strategy, K), [])][:K]
            for name, ids in cands.items():
                m = evaluate(rec, ids, K)
                per[(name, K)][qid] = m["recall"]
                for tt in list(rec.get("test_type") or []) + ["ALL"]:
                    for mk, mv in m.items():
                        if mv is not None:
                            agg[(name, K, tt)][mk].append(mv)

    out = dict(n_questions=len(recs), missing={k: v // max(1, len(args.ks)) for k, v in missing.items()}, cells={}, paired={})
    names = sorted({k[0] for k in per})
    for (name, K, tt), d in sorted(agg.items(), key=lambda x: (x[0][2], x[0][0], x[0][1])):
        out["cells"][f"{name}|{K}|{tt}"] = {mk: float(np.mean(v)) for mk, v in d.items()} | {"n_q": len(d["recall"])}
    for base in ("__topk", "__ref"):
        if not any(k[0] == base for k in per): continue
        for name in names:
            if name.startswith("__"): continue
            for K in args.ks:
                a, b = per[(name, K)], per[(base, K)]
                ids = sorted(set(a) & set(b))
                out["paired"][f"{name}-{base[2:]}|{K}"] = boot([a[i] - b[i] for i in ids])
    json.dump(out, open(args.out, "w"), indent=1)

    print(f"questions with reference evidence: {len(recs)}   missing selections: {dict(out['missing'])}")
    for tt in ("ALL", "in_distribution", "unseen_relation_type", "unseen_graph_type"):
        rows = [(n, K) for n in names for K in args.ks if (n, K, tt) in agg]
        if not rows: continue
        print("==", tt)
        for n, K in rows:
            d = agg[(n, K, tt)]
            print(f"  {n:22s} K={K:4d} recall {np.mean(d['recall']):.3f} prec {np.mean(d['precision']):.3f} "
                  f"ansR {np.mean(d['ans_recall']):.3f} n_sel {np.mean(d['n']):.1f} n={len(d['recall'])}")
    for k, v in out["paired"].items():
        print(f"  paired {k:34s} {v['diff']:+.4f} [{v['lo']:+.4f},{v['hi']:+.4f}] p={v['p']:.2g}")
    print("saved", args.out)


if __name__ == "__main__":
    main()
