# -*- coding: utf-8 -*-
"""V3.8 reader interventions: answer-chain position x serialization template, sub400.

Fixed evidence per question, only the serialization changes.
  positions: orig (selection order), start, middle, end  -- the answer chain moves as a block
  templates: triples (h, r, t), paths (seed-anchored DFS as in reader.py --format paths),
             nl (the relation 'r' links h and t)
  sources:   lhd = lhdL retrained K=50 seed 42; topk = score top-50 (control, triples template only)

Answer chain: shortest path in the selected subgraph from a seed to a gold answer; if unreachable,
all selected triples incident to a gold answer; if the gold is not in the selection, none (prompt
identical across positions, deduplicated).

python z11_reader_interventions.py [--limit N] [--workers 8]
"""
import argparse, concurrent.futures as cf, json, os, pickle, re, time
from collections import deque
import numpy as np
from openai import OpenAI

ID_SUFFIX = re.compile(r"\s*\((?:Q|P)\d+\)\s*$")
SYSTEM = ("Given a question and the associated retrieved knowledge graph triplets (subject, relation, object), you are asked to "
          "answer the question by combining the information contained in the triplets with your own knowledge. Notice that a "
          "knowledge triple like (a, student, b) means that b is a student of a (not viceversa!). Similarly, (a, child, b) means "
          "that b is a child of a. Similarly (a, doctoral advisor, b) means that b is the doctoral advisor of a. Make your responses "
          "as concise as possible, with your final answer between curly brackets {}.")
FEW = [
    {"role": "user", "content": "Question: Yamaji Motoharu was a general in an army of which Empire?\nKnowledge Triplets: Imperial Japanese Army, allegiance, Empire of Japan\nYamaji Motoharu, member of, Imperial Japanese Army\nYamaji Motoharu, military rank, general\n"},
    {"role": "assistant", "content": "Answer: The answer to the question is {Empire of Japan}."},
    {"role": "user", "content": "Which member of the British Army took part in the Summer Olympics in both 1956 and 1960?\nKnowledge Triplets: Nik Stuart, military branch, British Army\nNik Stuart, participant in, 1956 Summer Olympics\n1956 Summer Olympics, place of event, Melbourne\nNik Stuart, participant in, 1960 Summer Olympics\n"},
    {"role": "assistant", "content": "Answer: The answer is {Nik Stuart}."},
]
P = r"D:\scsa_work\data\proc\test_sub400.pkl"
SEL = r"D:\scsa_work\runs\lhd\sel_lhdLretr_s42.pkl"
SCORES = r"D:\scsa_work\runs\scores_full_gte_test_s42.pkl"
OUT = r"D:\scsa_work\runs\ext\reader_int"
K = 50


def clean(s):
    return ID_SUFFIX.sub("", s).strip()


def exact_match(response, answers):
    cr = response.strip().replace(" ", "").lower()
    fa = re.findall(r"\{(.*?)\}", cr)
    final = fa[-1] if fa and fa[-1] not in ["yes", "no"] else cr
    for a in answers:
        ca = a.strip().replace(" ", "").lower()
        if final == ca or ca in final or final in ca:
            return True
    return False


def triples_to_paths(r, sel):
    adj = {}
    for i in sel:
        h, t = int(r["h"][i]), int(r["t"][i])
        adj.setdefault(h, []).append((t, i, True)); adj.setdefault(t, []).append((h, i, False))
    used, lines = set(), []
    ent = lambda x: clean(r["ent_labels"][x]); rel = lambda i: clean(r["rel_labels"][r["r"][i]])

    def walk(node, depth, text, path_used):
        extended = False
        if depth < 4:
            for nb, i, fwd in adj.get(node, []):
                if i in path_used:
                    continue
                extended = True
                seg = f" --{rel(i)}--> {ent(nb)}" if fwd else f" <--{rel(i)}-- {ent(nb)}"
                walk(nb, depth + 1, text + seg, path_used | {i})
        if not extended and depth > 0:
            lines.append(text); used.update(path_used)

    for s in r["seed_ids"]:
        walk(int(s), 0, ent(int(s)), frozenset())
        if len(lines) > 60:
            break
    lines = list(dict.fromkeys(lines))[:60]
    for i in sel:
        if i not in used:
            lines.append(f"{ent(int(r['h'][i]))} --{rel(i)}--> {ent(int(r['t'][i]))}")
    return lines


def answer_gold(r):
    return set(int(a) for a in r["answer_ids"])


def chain_edges(r, sel):
    """Return (edge positions in sel, mode). mode: path, seed_answer, incident, none."""
    gold = answer_gold(r)
    if not gold:
        return [], "none"
    h = [int(r["h"][i]) for i in sel]; t = [int(r["t"][i]) for i in sel]
    adj = {}
    for pos in range(len(sel)):
        adj.setdefault(h[pos], []).append((t[pos], pos))
        adj.setdefault(t[pos], []).append((h[pos], pos))
    seeds = [int(s) for s in r["seed_ids"]]
    for s in seeds:
        if s in gold:
            return [], "seed_answer"
    prev = {}; seen = set(seeds); q = deque(seeds); hit = None
    while q and hit is None:
        u = q.popleft()
        for v, pos in adj.get(u, []):
            if v in seen:
                continue
            seen.add(v); prev[v] = (u, pos)
            if v in gold:
                hit = v; break
            q.append(v)
    if hit is not None:
        pos_list, cur = [], hit
        while cur in prev:
            u, pos = prev[cur]; pos_list.append(pos); cur = u
        return sorted(pos_list), "path"
    inc = [pos for pos in range(len(sel)) if h[pos] in gold or t[pos] in gold]
    return inc, ("incident" if inc else "none")


def move_block(lines, block, order):
    if order == "orig" or not block:
        return list(lines)
    bs = set(block)
    chain = [lines[i] for i in block if i < len(lines)]
    rest = [l for i, l in enumerate(lines) if i not in bs]
    if order == "start":
        return chain + rest
    if order == "end":
        return rest + chain
    if order == "middle":
        mid = len(rest) // 2
        return rest[:mid] + chain + rest[mid:]
    raise ValueError(order)


def build_lines(r, sel, template):
    if sel and isinstance(sel[0], str):
        lines = list(sel)
        gold_txt = [clean(r["ent_labels"][a]).lower() for a in r["answer_ids"]]
        block = [i for i, l in enumerate(lines) if any(g and g in l.lower() for g in gold_txt)]
        return lines, block, ("path" if block else "none")
    ent = lambda x: clean(r["ent_labels"][x])
    if template == "triples":
        lines = [f"{ent(int(r['h'][i]))}, {clean(r['rel_labels'][int(r['r'][i])])}, {ent(int(r['t'][i]))}" for i in sel]
        block, mode = chain_edges(r, sel)
        return lines, block, mode
    if template == "nl":
        lines = [f"The relation '{clean(r['rel_labels'][int(r['r'][i])])}' links {ent(int(r['h'][i]))} and {ent(int(r['t'][i]))}."
                 for i in sel]
        block, mode = chain_edges(r, sel)
        return lines, block, mode
    if template == "paths":
        lines = triples_to_paths(r, sel)
        gold_txt = [clean(r["ent_labels"][a]).lower() for a in r["answer_ids"]]
        block = [i for i, l in enumerate(lines) if any(g and g in l.lower() for g in gold_txt)]
        mode = "path" if block else "none"
        return lines, block, mode
    raise ValueError(template)


def prompt_of(r, kt):
    return [{"role": "user", "content": SYSTEM}] + FEW + [{"role": "user", "content": f"Question: {r['question']}\n Knowledge Triplets: {kt}"}]


def call_api(client, msgs, model):
    err = ""
    for attempt in range(6):
        try:
            kw = dict(model=model, messages=msgs, temperature=0, max_tokens=300,
                      extra_body={"thinking": {"type": "disabled"}})
            resp = client.chat.completions.create(**kw)
            txt = resp.choices[0].message.content or ""
            return txt, resp.usage.prompt_tokens, ""
        except Exception as e:
            err = str(e); time.sleep(2 + 3 * attempt)
    return "", 0, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default="deepseek-v4-flash")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")
    recs = pickle.load(open(P, "rb")); sels = pickle.load(open(SEL, "rb"))
    scores = pickle.load(open(SCORES, "rb"))
    if args.limit:
        recs = recs[: args.limit]
    tasks = []  # (cell, qid, prompt_text, meta)
    for r in recs:
        qid = r["id"]
        if qid not in sels:
            continue
        sel_lhd = list(sels[qid][("lhd", K)])
        sel_topk = [int(i) for i in np.argsort(-np.asarray(scores[qid]))[:K]]
        for src, sel, templates in (("lhd", sel_lhd, ("triples", "paths", "nl")),
                                    ("topk", sel_topk, ("triples",))):
            for tpl in templates:
                lines, block, mode = build_lines(r, sel, tpl)
                for order in ("orig", "start", "middle", "end"):
                    ordered = move_block(lines, block, order)
                    kt = "\n".join(ordered)
                    tasks.append((f"{src}|{tpl}|{order}", qid, kt, dict(chain_mode=mode, n_lines=len(lines), n_block=len(block))))
    # dedupe identical prompts within a question; one API call serves every cell of that question with the same evidence text
    uniq = {}
    for cell, qid, kt, meta in tasks:
        uniq.setdefault((qid, kt), None)
    print(f"cells={len(set(t[0] for t in tasks))} tasks={len(tasks)} unique_prompts={len(uniq)}", flush=True)

    rec_by_qid = {r["id"]: r for r in recs}
    prompt_of_key = {key: prompt_of(rec_by_qid[key[0]], key[1]) for key in uniq}

    def work(key):
        return key, call_api(client, prompt_of_key[key], args.model)

    results = {}
    todo = list(uniq)
    t0 = time.time()
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for n, (key, (txt, tok, err)) in enumerate(ex.map(work, todo)):
            results[key] = dict(answer=txt, tokens=tok, error=err)
            if n % 100 == 0:
                print(f"{n}/{len(todo)} {time.time()-t0:.0f}s", flush=True)
    # fan out to cells
    cells = {}
    for cell, qid, kt, meta in tasks:
        r = rec_by_qid[qid]
        golds = list(dict.fromkeys([clean(r["ent_labels"][a]) for a in r["answer_ids"]] + list(r.get("answers_text", []))))
        res = results[(qid, kt)]
        em = exact_match(res["answer"], golds) if not res["error"] else False
        cells.setdefault(cell, {})[str(qid)] = dict(em=em, answer=res["answer"], error=res["error"],
                                                     tokens=res["tokens"], chain_mode=meta["chain_mode"],
                                                     n_lines=meta["n_lines"], n_block=meta["n_block"],
                                                     test_type=r["test_type"])
    summary = {}
    for cell, d in cells.items():
        json.dump(d, open(os.path.join(OUT, f"rr_{cell.replace('|','_')}.json"), "w", encoding="utf-8"))
        xs = [v["em"] for v in d.values()]
        errs = sum(1 for v in d.values() if v["error"])
        by = {}
        for v in d.values():
            for tt in list(v["test_type"]) + ["ALL"]:
                by.setdefault(tt, []).append(v["em"])
        summary[cell] = dict(n=len(xs), em=float(np.mean(xs)), errors=errs,
                             chains={m: sum(1 for v in d.values() if v["chain_mode"] == m) for m in ("path", "seed_answer", "incident", "none")},
                             by_type={k: float(np.mean(v)) for k, v in by.items()})
        print(f"{cell:22s} EM={np.mean(xs):.4f} n={len(xs)} errors={errs} chains={summary[cell]['chains']}")
    json.dump(summary, open(os.path.join(OUT, "rr_summary.json"), "w"), indent=1)
    print("saved", os.path.join(OUT, "rr_summary.json"))


if __name__ == "__main__":
    main()
