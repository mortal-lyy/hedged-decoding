# -*- coding: utf-8 -*-
"""E10d pilot (validation set, seed-42 scores): can a cheap LLM verifier put the true answer into the shortlist more
often than path cost does?
 Stage A: label-only screening of the top-100 path-cost candidates -> up to 10 picks.
 Stage B: chain verification of a 10-candidate shortlist (each with its cheapest evidence chain) -> up to 3 picks.
Reports hit@k of the gold answer for the verifier against the path-cost ranking on the same pools.

python e10d_verifier_pilot.py --n 300 --workers 6
"""
import argparse, json, os, re, pickle, concurrent.futures as cf, numpy as np
from collections import defaultdict
from openai import OpenAI
from assemble import bounded_dijkstra, path_triples, EPS

ID = re.compile(r"\s*\((?:Q|P)\d+\)\s*$")
clean = lambda s: ID.sub("", s).strip()


def star_candidates(r, s, D):
    h, t, n = r["h"], r["t"], len(r["ent_labels"]); seeds = r["seed_ids"]; seed_set = set(seeds)
    w = -np.log(s + EPS); adj = [[] for _ in range(n)]
    for i in range(len(h)):
        adj[h[i]].append((t[i], i, w[i])); adj[t[i]].append((h[i], i, w[i]))
    reach, parents = [], []
    for sd in seeds:
        oc, par = bounded_dijkstra(adj, sd, D, n); reach.append(oc); parents.append(par)
    cand = defaultdict(lambda: [0.0, 0])
    for oc in reach:
        for v, (c, d) in oc.items():
            if v not in seed_set:
                cand[v][0] += c; cand[v][1] += 1
    need = len(seeds)
    ranked = [v for v, _ in sorted(cand.items(), key=lambda kv: (-(kv[1][1] >= need), -kv[1][1], kv[1][0]))]
    return ranked, reach, parents


def chain_text(r, v, reach, parents):
    lines = []
    for oc, par in zip(reach, parents):
        if v in oc:
            tids = path_triples(par, v, oc[v][1])[::-1]
            seg = " ; ".join(f"({clean(r['ent_labels'][r['h'][i]])}, {clean(r['rel_labels'][r['r'][i]])}, {clean(r['ent_labels'][r['t'][i]])})" for i in tids)
            lines.append(seg)
    return " | ".join(lines)


def ask(client, model, prompt, max_tokens=120):
    kw = dict(model=model, messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=max_tokens,
              extra_body={"thinking": {"type": "disabled"}})
    resp = client.chat.completions.create(**kw)
    return resp.choices[0].message.content, resp.usage.prompt_tokens


def parse_nums(txt, n):
    out = []
    for x in re.findall(r"\d+", txt):
        i = int(x)
        if 1 <= i <= n and i not in out:
            out.append(i)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=300); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--pool", type=int, default=100); ap.add_argument("--short", type=int, default=10); ap.add_argument("--model", default="deepseek-v4-flash"); ap.add_argument("--pkl", default=r"D:\scsa_work\data\proc\val.pkl"); ap.add_argument("--scores", default=r"D:\scsa_work\runs\scores_full_gte_val_s42.pkl"); ap.add_argument("--out", default=r"D:\scsa_work\runs\e10d_verifier_pilot_val.json")
    args = ap.parse_args()
    recs = [r for r in pickle.load(open(args.pkl, "rb")) if r["gold_mask"].sum() > 0 and r["seed_ids"]][: args.n]
    scores = pickle.load(open(args.scores, "rb"))
    client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")

    def work(r):
        s = scores[r["id"]]; ranked, reach, parents = star_candidates(r, s, 3); ans = set(r["answer_ids"])
        pool = ranked[: args.pool]; out = {"id": r["id"], "pool_hit": any(v in ans for v in pool)}
        pc = lambda lst, k: any(v in ans for v in lst[:k])
        out["pc_hit"] = {k: pc(ranked, k) for k in (1, 3, 5, 10)}
        # stage A: labels only
        pa = (f"Question: {r['question']}\nBelow are candidate answer entities found in a knowledge graph near the question's entities. "
              f"Pick the {args.short} candidates most likely to be the answer, most likely first. Reply with the numbers only, comma-separated.\n" +
              "\n".join(f"{i+1}. {clean(r['ent_labels'][v])}" for i, v in enumerate(pool)))
        txt, tokA = ask(client, args.model, pa, 60); picksA = [pool[i - 1] for i in parse_nums(txt, len(pool))][: args.short]
        out["A_hit"] = {k: any(v in ans for v in picksA[:k]) for k in (1, 3, 5, 10)}; out["A_tokens"] = tokA
        # stage B: chains for the path-cost top-10 (independent of stage A) and for the stage-A shortlist
        res = {}
        for name, short in (("B_pc", ranked[: args.short]), ("B_A", picksA)):
            if not short:
                res[name] = {k: False for k in (1, 3)}; continue
            pb = (f"Question: {r['question']}\nEach candidate below comes with the knowledge-graph evidence chain that connects it to the question's entities "
                  f"(triples are (subject, relation, object)). Pick the 3 candidates whose chains best answer the question, best first. "
                  f"Reply with the numbers only, comma-separated.\n" +
                  "\n".join(f"{i+1}. {clean(r['ent_labels'][v])}: {chain_text(r, v, reach, parents)}" for i, v in enumerate(short)))
            txt, tokB = ask(client, args.model, pb, 40); picks = [short[i - 1] for i in parse_nums(txt, len(short))][:3]
            res[name] = {k: any(v in ans for v in picks[:k]) for k in (1, 3)}; res[name + "_tokens"] = tokB
        out.update(res); return out

    results = []
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for i, o in enumerate(ex.map(work, recs)):
            results.append(o)
            if (i + 1) % 50 == 0: print("done", i + 1, flush=True)
    json.dump(results, open(args.out, "w"), indent=1)
    n = len(results); m = lambda f: np.mean([f(o) for o in results])
    print(f"n={n}  answer in top-{args.pool} pool: {m(lambda o: o['pool_hit']):.3f}")
    print("path-cost      hit@1/3/5/10:", " ".join(f"{m(lambda o, k=k: o['pc_hit'][k]):.3f}" for k in (1, 3, 5, 10)))
    print("stage A labels hit@1/3/5/10:", " ".join(f"{m(lambda o, k=k: o['A_hit'][k]):.3f}" for k in (1, 3, 5, 10)), f"| mean tokens {m(lambda o: o['A_tokens']):.0f}")
    print("stage B chains on path-cost top-10  hit@1/3:", " ".join(f"{m(lambda o, k=k: o['B_pc'][k]):.3f}" for k in (1, 3)), f"| tokens {m(lambda o: o.get('B_pc_tokens', 0)):.0f}")
    print("stage B chains on stage-A shortlist hit@1/3:", " ".join(f"{m(lambda o, k=k: o['B_A'][k]):.3f}" for k in (1, 3)), f"| tokens {m(lambda o: o.get('B_A_tokens', 0)):.0f}")


if __name__ == "__main__":
    main()

