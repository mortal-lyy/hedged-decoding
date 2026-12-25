# -*- coding: utf-8 -*-
"""E2 baseline: LLM direct re-ranking of triples.  The top-N triples of the scorer (N=100) are shown to the LLM, which picks K of them;
selection = picked (in order) then top-K fill.  Same LLM, cache and key handling as vhd.py.
python llm_rerank_baseline.py --pkl test.pkl --scores s.pkl --tag rerank_s42 --ks 25 50 --out-metrics m.json --sel sel.pkl"""
import argparse, json, os, pickle, re, time, concurrent.futures as cf
from collections import defaultdict
import numpy as np
from assemble import fill, evaluate
from vhd import LLM, clean, parse_nums


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--scores", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=100); ap.add_argument("--ks", nargs="+", type=int, default=[25, 50])
    ap.add_argument("--out-metrics", required=True); ap.add_argument("--sel", default=None); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--model", default="deepseek-v4-flash"); ap.add_argument("--base-url", default="https://api.deepseek.com"); ap.add_argument("--api-key", default=None)
    ap.add_argument("--no-thinking-flag", action="store_true")
    args = ap.parse_args()
    recs = [r for r in pickle.load(open(args.pkl, "rb")) if r["gold_mask"].sum() > 0 and r["seed_ids"]]
    scores = pickle.load(open(args.scores, "rb"))
    llm = LLM(args.tag, model=args.model, base_url=args.base_url, api_key=args.api_key, thinking_flag=not args.no_thinking_flag)
    t0 = time.time()

    def work(r):
        s = scores[r["id"]]; top = [int(i) for i in np.argsort(-s)[: args.n]]
        out = {}
        for K in args.ks:
            key = f"T|{r['id']}|{args.n}|{K}"
            pr = (f"Question: {r['question']}\nBelow are {len(top)} knowledge-graph triples (subject, relation, object) retrieved for the question. "
                  f"Select the {K} triples that are most useful as evidence for answering it, most useful first. Reply with the numbers only, comma-separated.\n" +
                  "\n".join(f"{i+1}. ({clean(r['ent_labels'][r['h'][t]])}, {clean(r['rel_labels'][r['r'][t]])}, {clean(r['ent_labels'][r['t'][t]])})" for i, t in enumerate(top)))
            o = llm.ask(key, pr, 400)
            picked = [top[i - 1] for i in parse_nums(o["text"], len(top))][:K]
            out[K] = (fill(picked, s, K), o["tokens"])
        return r["id"], out

    res = {}
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for i, (qid, o) in enumerate(ex.map(work, recs)):
            res[qid] = o
            if (i + 1) % 100 == 0: print(f"  {i+1}/{len(recs)} {time.time()-t0:.0f}s", flush=True)
    llm.save()
    sel = pickle.load(open(args.sel, "rb")) if (args.sel and os.path.exists(args.sel)) else {}
    agg = defaultdict(lambda: defaultdict(list)); tok = defaultdict(list)
    for r in recs:
        d = sel.setdefault(r["id"], {})
        for K in args.ks:
            chosen, tk = res[r["id"]][K]; d[("llmrr", K)] = chosen; tok[K].append(tk)
            m = evaluate(r, chosen, K)
            for tt in list(r["test_type"]) + ["ALL"]:
                agg[(K, tt)]["recall"].append(m["recall"]); agg[(K, tt)]["ans_recall"].append(m["ans_recall"] or 0.0)
    if args.sel: pickle.dump(sel, open(args.sel, "wb"), protocol=4)
    metrics = {f"{K}|{tt}": {k: float(np.mean(v)) for k, v in d.items()} for (K, tt), d in agg.items()}
    metrics["tokens"] = {str(K): float(np.mean(v)) for K, v in tok.items()}
    json.dump(metrics, open(args.out_metrics, "w"), indent=1)
    for K in args.ks:
        print(f"LLM rerank K={K}: recall {metrics[f'{K}|ALL']['recall']:.3f} ansR {metrics[f'{K}|ALL']['ans_recall']:.3f} | " +
              " ".join(f"{tt[:12]}={metrics[f'{K}|{tt}']['recall']:.3f}" for tt in ("in_distribution", "unseen_relation_type", "unseen_graph_type") if f"{K}|{tt}" in metrics) +
              f" | prompt tokens {metrics['tokens'][str(K)]:.0f}")


if __name__ == "__main__":
    main()
