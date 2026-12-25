# -*- coding: utf-8 -*-
"""E10h pilot (validation, seed-42 scores): three-level LLM screening
  R: relation-path signatures (top-50 by cost) -> pick up to 5
  A: entity labels inside the picked signatures (<=100) -> pick up to 10
  B: chains of the 10 -> pick up to 3
Reports where the gold answer lands at each level, against the path-cost ordering.

python e10h_relpath_pilot.py --n 300 --workers 6 [--pkl val.pkl --scores scores_full_gte_val_s42.pkl]
"""
import argparse, json, os, re, pickle, concurrent.futures as cf, numpy as np
from collections import defaultdict
from openai import OpenAI
from assemble import bounded_dijkstra, path_triples, EPS

ID = re.compile(r"\s*\((?:Q|P)\d+\)\s*$")
clean = lambda s: ID.sub("", s).strip()


def signatures(r, s, D=3):
    h, t, rel, n = r["h"], r["t"], r["r"], len(r["ent_labels"]); seeds = r["seed_ids"]; seed_set = set(seeds)
    w = -np.log(s + EPS); adj = [[] for _ in range(n)]
    for i in range(len(h)):
        adj[h[i]].append((t[i], i, w[i])); adj[t[i]].append((h[i], i, w[i]))
    reach, parents = [], []
    for sd in seeds:
        oc, par = bounded_dijkstra(adj, sd, D, n); reach.append(oc); parents.append(par)
    cand = {}
    full = [v for v in set().union(*[set(oc) for oc in reach]) if v not in seed_set and all(v in oc for oc in reach)]
    for v in full:
        sig = []
        for oc, par in zip(reach, parents):
            tids = path_triples(par, v, oc[v][1])[::-1]; seq = []; node = None
            for i in tids:
                fwd = (node is None and h[i] in seed_set) or (node is not None and h[i] == node)
                seq.append((int(rel[i]), fwd)); node = t[i] if fwd else h[i]
            sig.append(tuple(seq))
        cand[v] = (tuple(sig), sum(oc[v][0] for oc in reach))
    groups = defaultdict(list)
    for v, (sig, c) in cand.items(): groups[sig].append((c, v))
    for g in groups: groups[g].sort()
    order = sorted(groups, key=lambda g: groups[g][0][0])
    return cand, groups, order, reach, parents


def sig_text(r, sig):
    parts = []
    for sd, seq in zip(r["seed_ids"], sig):
        s = clean(r["ent_labels"][sd])
        for rid, fwd in seq:
            s += (f" --{clean(r['rel_labels'][rid])}--> " if fwd else f" <--{clean(r['rel_labels'][rid])}-- ")
        parts.append(s + "?")
    return "  &  ".join(parts)


def chain_text(r, v, reach, parents):
    lines = []
    for oc, par in zip(reach, parents):
        if v in oc:
            tids = path_triples(par, v, oc[v][1])[::-1]
            lines.append(" ; ".join(f"({clean(r['ent_labels'][r['h'][i]])}, {clean(r['rel_labels'][r['r'][i]])}, {clean(r['ent_labels'][r['t'][i]])})" for i in tids))
    return " | ".join(lines)


def ask(client, model, prompt, max_tokens=60):
    resp = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=max_tokens,
                                          extra_body={"thinking": {"type": "disabled"}})
    return resp.choices[0].message.content, resp.usage.prompt_tokens


def parse_nums(txt, n):
    out = []
    for x in re.findall(r"\d+", txt):
        i = int(x)
        if 1 <= i <= n and i not in out: out.append(i)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=300); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--pkl", default=r"D:\scsa_work\data\proc\val.pkl"); ap.add_argument("--scores", default=r"D:\scsa_work\runs\scores_full_gte_val_s42.pkl")
    ap.add_argument("--ids", default=None, help="json list of question ids to use (e.g. a hard-validation subset)")
    ap.add_argument("--nsig", type=int, default=50); ap.add_argument("--ksig", type=int, default=5); ap.add_argument("--model", default="deepseek-v4-flash")
    ap.add_argument("--out", default=r"D:\scsa_work\runs\e10h_relpath_pilot.json")
    args = ap.parse_args()
    recs = [r for r in pickle.load(open(args.pkl, "rb")) if r["gold_mask"].sum() > 0 and r["seed_ids"]]
    if args.ids:
        keep = set(json.load(open(args.ids))); recs = [r for r in recs if r["id"] in keep]
    recs = recs[: args.n]
    scores = pickle.load(open(args.scores, "rb"))
    client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")

    def work(r):
        s = scores[r["id"]]; ans = set(r["answer_ids"]); out = {"id": r["id"], "split": [x for x in r["test_type"] if x != "ALL"]}
        cand, groups, order, reach, parents = signatures(r, s)
        gold_sigs = {cand[v][0] for v in cand if v in ans}
        out["gold_reachable"] = bool(gold_sigs)
        top = order[: args.nsig]
        out["gold_sig_in_top"] = any(g in gold_sigs for g in top)
        ent_cost = sorted(cand, key=lambda v: cand[v][1]); out["pc_hit"] = {k: any(v in ans for v in ent_cost[:k]) for k in (1, 3, 5, 10, 100)}
        # level R
        pr = (f"Question: {r['question']}\nBelow are relation paths in a knowledge graph that lead from the question's entities to candidate answers "
              f"(? marks the candidate). Pick the {args.ksig} paths most likely to lead to the answer, most likely first. Reply with the numbers only, comma-separated.\n" +
              "\n".join(f"{i+1}. {sig_text(r, g)}" for i, g in enumerate(top)))
        txt, tokR = ask(client, args.model, pr); picks = [top[i - 1] for i in parse_nums(txt, len(top))][: args.ksig]
        out["R_hit"] = {k: any(g in gold_sigs for g in picks[:k]) for k in (1, 3, 5)}; out["R_tokens"] = tokR
        pool = []
        for g in picks: pool += [v for _, v in groups[g]]
        pool = sorted(set(pool), key=lambda v: cand[v][1])[:100]
        out["pool_size"] = len(pool); out["pool_hit"] = any(v in ans for v in pool)
        if not pool:
            out["A_hit"] = {k: False for k in (1, 3, 5, 10)}; out["B_hit"] = {k: False for k in (1, 3)}; return out
        pa = (f"Question: {r['question']}\nCandidate answer entities:\n" + "\n".join(f"{i+1}. {clean(r['ent_labels'][v])}" for i, v in enumerate(pool)) +
              "\nPick the 10 candidates most likely to be the answer, most likely first. Reply with the numbers only, comma-separated.")
        txt, tokA = ask(client, args.model, pa); picksA = [pool[i - 1] for i in parse_nums(txt, len(pool))][:10]
        out["A_hit"] = {k: any(v in ans for v in picksA[:k]) for k in (1, 3, 5, 10)}; out["A_tokens"] = tokA
        if not picksA:
            out["B_hit"] = {k: False for k in (1, 3)}; return out
        pb = (f"Question: {r['question']}\nEach candidate below comes with the knowledge-graph evidence chain that connects it to the question's entities "
              f"(triples are (subject, relation, object)). Pick the 3 candidates whose chains best answer the question, best first. Reply with the numbers only, comma-separated.\n" +
              "\n".join(f"{i+1}. {clean(r['ent_labels'][v])}: {chain_text(r, v, reach, parents)}" for i, v in enumerate(picksA)))
        txt, tokB = ask(client, args.model, pb, 40); picksB = [picksA[i - 1] for i in parse_nums(txt, len(picksA))][:3]
        out["B_hit"] = {k: any(v in ans for v in picksB[:k]) for k in (1, 3)}; out["B_tokens"] = tokB
        return out

    results = []
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for i, o in enumerate(ex.map(work, recs)):
            results.append(o)
            if (i + 1) % 50 == 0: print("done", i + 1, flush=True)
    json.dump(results, open(args.out, "w"), indent=1)
    m = lambda f: np.mean([f(o) for o in results])
    print(f"n={len(results)} gold reachable {m(lambda o: o['gold_reachable']):.3f}; gold signature in top-{args.nsig}: {m(lambda o: o['gold_sig_in_top']):.3f}")
    print("path-cost entity hit@1/3/5/10/100:", " ".join(f"{m(lambda o, k=k: o['pc_hit'][k]):.3f}" for k in (1, 3, 5, 10, 100)))
    print(f"level R picked-signature hit@1/3/5: " + " ".join(f"{m(lambda o, k=k: o['R_hit'][k]):.3f}" for k in (1, 3, 5)) + f" | tokens {m(lambda o: o['R_tokens']):.0f}")
    print(f"entity pool after R: size median {np.median([o['pool_size'] for o in results]):.0f}, coverage {m(lambda o: o['pool_hit']):.3f}")
    print("level A hit@1/3/5/10:", " ".join(f"{m(lambda o, k=k: o['A_hit'][k]):.3f}" for k in (1, 3, 5, 10)), f"| tokens {m(lambda o: o.get('A_tokens', 0)):.0f}")
    print("level B hit@1/3:", " ".join(f"{m(lambda o, k=k: o['B_hit'][k]):.3f}" for k in (1, 3)), f"| tokens {m(lambda o: o.get('B_tokens', 0)):.0f}")
    splits = sorted({x for o in results for x in o["split"]})
    for x in splits:
        sub = [o for o in results if x in o["split"]]
        if sub:
            mm = lambda f: np.mean([f(o) for o in sub])
            print(f"  split {x} n={len(sub)}: pc@5 {mm(lambda o: o['pc_hit'][5]):.3f} | R@5 {mm(lambda o: o['R_hit'][5]):.3f} pool {mm(lambda o: o['pool_hit']):.3f} A@5 {mm(lambda o: o['A_hit'][5]):.3f} B@1 {mm(lambda o: o['B_hit'][1]):.3f} B@3 {mm(lambda o: o['B_hit'][3]):.3f}")


if __name__ == "__main__":
    main()
