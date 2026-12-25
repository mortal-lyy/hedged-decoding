# -*- coding: utf-8 -*-
"""E10k pilot: chain verification as the main LLM step, over three shortlists:
  (a) path-cost top-10            (b) path-cost top-20
  (c) path-cost top-10 U top-10 entities of the LLM-picked relation paths (level R, 5 picks from the top-50 signatures)
Each shortlist -> one chain-verification call (pick up to 3).  Reports hit@1/3 of the gold answer and tokens.

python e10k_chain_pilot.py --pkl ... --scores ... --out ... --n 400 --workers 4
"""
import argparse, json, os, re, pickle, concurrent.futures as cf, numpy as np
from openai import OpenAI
from e10h_relpath_pilot import signatures, sig_text, chain_text, ask, parse_nums, clean


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=400); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pkl", required=True); ap.add_argument("--scores", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="deepseek-v4-flash")
    args = ap.parse_args()
    recs = [r for r in pickle.load(open(args.pkl, "rb")) if r["gold_mask"].sum() > 0 and r["seed_ids"]][: args.n]
    scores = pickle.load(open(args.scores, "rb"))
    client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")

    def verify(r, short, reach, parents):
        if not short: return [], 0
        pb = (f"Question: {r['question']}\nEach candidate below comes with the knowledge-graph evidence chain that connects it to the question's entities "
              f"(triples are (subject, relation, object)). Pick the 3 candidates whose chains best answer the question, best first. Reply with the numbers only, comma-separated.\n" +
              "\n".join(f"{i+1}. {clean(r['ent_labels'][v])}: {chain_text(r, v, reach, parents)}" for i, v in enumerate(short)))
        txt, tok = ask(client, args.model, pb, 40)
        return [short[i - 1] for i in parse_nums(txt, len(short))][:3], tok

    def work(r):
        s = scores[r["id"]]; ans = set(r["answer_ids"]); out = {"id": r["id"]}
        cand, groups, order, reach, parents = signatures(r, s)
        pc = sorted(cand, key=lambda v: cand[v][1])
        out["pc_hit"] = {k: any(v in ans for v in pc[:k]) for k in (1, 3, 5, 10, 20)}
        # level R
        top = order[:50]
        pr = (f"Question: {r['question']}\nBelow are relation paths in a knowledge graph that lead from the question's entities to candidate answers "
              f"(? marks the candidate). Pick the 5 paths most likely to lead to the answer, most likely first. Reply with the numbers only, comma-separated.\n" +
              "\n".join(f"{i+1}. {sig_text(r, g)}" for i, g in enumerate(top)))
        txt, tokR = ask(client, args.model, pr); picks = [top[i - 1] for i in parse_nums(txt, len(top))][:5]
        rpool = []
        for g in picks: rpool += [v for _, v in groups[g]]
        rpool = sorted(set(rpool), key=lambda v: cand[v][1])
        out["R_tokens"] = tokR; out["rpool10_hit"] = any(v in ans for v in rpool[:10])
        lists = {"a_pc10": pc[:10], "b_pc20": pc[:20]}
        u = list(pc[:10]); [u.append(v) for v in rpool[:10] if v not in u]; lists["c_union"] = u
        out["c_cov"] = any(v in ans for v in u); out["c_size"] = len(u)
        for name, short in lists.items():
            picksB, tok = verify(r, short, reach, parents)
            out[name] = {"hit1": bool(picksB and picksB[0] in ans), "hit3": any(v in ans for v in picksB), "tokens": tok}
        return out

    results = []
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for i, o in enumerate(ex.map(work, recs)):
            results.append(o)
            if (i + 1) % 50 == 0: print("done", i + 1, flush=True)
    json.dump(results, open(args.out, "w"), indent=1)
    m = lambda f: np.mean([f(o) for o in results])
    print(f"n={len(results)} path-cost hit@1/3/5/10/20: " + " ".join(f"{m(lambda o, k=k: o['pc_hit'][k]):.3f}" for k in (1, 3, 5, 10, 20)))
    print(f"R-pool top-10 coverage {m(lambda o: o['rpool10_hit']):.3f} (R tokens {m(lambda o: o['R_tokens']):.0f}); union shortlist coverage {m(lambda o: o['c_cov']):.3f}, size {m(lambda o: o['c_size']):.1f}")
    for name in ("a_pc10", "b_pc20", "c_union"):
        print(f"{name:8s} chain-verified hit@1 {m(lambda o: o[name]['hit1']):.3f} hit@3 {m(lambda o: o[name]['hit3']):.3f} | tokens {m(lambda o: o[name]['tokens']):.0f}")


if __name__ == "__main__":
    main()
