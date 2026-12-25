"""LLM reader over retrieved triples (DeepSeek, thinking disabled). Computes EM-Hits as in synth_kgqa/eval.py.

python reader.py --pkl test.pkl --sel selections.pkl --strategy scsa --k 100 --out reader_scsa_100.json [--limit N]
"""
import argparse, concurrent.futures as cf, json, os, pickle, re, time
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
    {"role": "user", "content": "Question: Which member of the British Army took part in the Summer Olympics in both 1956 and 1960?\nKnowledge Triplets: Nik Stuart, military branch, British Army\nNik Stuart, participant in, 1956 Summer Olympics\n1956 Summer Olympics, place of event, Melbourne\nNik Stuart, participant in, 1960 Summer Olympics\n"},
    {"role": "assistant", "content": "Answer: The answer is {Nik Stuart}."},
]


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
    """Verbalize the selected subgraph as seed-anchored paths (DFS from seeds over selected triples, max depth 4),
    plus any leftover triples as standalone lines."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--sel", required=True)
    ap.add_argument("--strategy", required=True); ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="deepseek-v4-flash"); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-evidence", action="store_true")
    ap.add_argument("--format", choices=["triples", "paths"], default="triples")
    ap.add_argument("--base-url", default="https://api.deepseek.com"); ap.add_argument("--api-key", default=None)
    ap.add_argument("--no-thinking-flag", action="store_true", help="do not send the DeepSeek thinking-disable extra_body (for local servers)")
    args = ap.parse_args()
    client = OpenAI(api_key=args.api_key or os.environ.get("DEEPSEEK_API_KEY", "x"), base_url=args.base_url)
    recs = pickle.load(open(args.pkl, "rb"))
    sels = pickle.load(open(args.sel, "rb"))
    done = {}
    if os.path.exists(args.out):
        done = {int(k): v for k, v in json.load(open(args.out, encoding="utf-8")).items()}
    jobs = []
    for r in recs:
        if r["id"] in done or r["id"] not in sels or (args.strategy, args.k) not in sels[r["id"]]:
            continue
        jobs.append(r)
    if args.limit:
        jobs = jobs[: args.limit]
    print("jobs", len(jobs), "already done", len(done), flush=True)

    def run(r):
        sel = sels[r["id"]][(args.strategy, args.k)]
        if sel and isinstance(sel[0], str):
            lines = sel
        elif args.format == "paths":
            lines = triples_to_paths(r, sel)
        else:
            lines = [f"{clean(r['ent_labels'][r['h'][i]])}, {clean(r['rel_labels'][r['r'][i]])}, {clean(r['ent_labels'][r['t'][i]])}" for i in sel]
        kt = "" if args.no_evidence else "\n".join(lines)
        msgs = [{"role": "user", "content": SYSTEM}] + FEW + [{"role": "user", "content": f"Question: {r['question']}\n Knowledge Triplets: {kt}"}]
        for attempt in range(5):
            try:
                kw = dict(model=args.model, messages=msgs, temperature=0, max_tokens=300)
                if not args.no_thinking_flag:
                    kw["extra_body"] = {"thinking": {"type": "disabled"}}
                resp = client.chat.completions.create(**kw)
                txt = resp.choices[0].message.content or ""
                answers = list(dict.fromkeys([clean(r["ent_labels"][a]) for a in r["answer_ids"]] + list(r.get("answers_text", []))))
                return r["id"], dict(answer=txt, em=exact_match(txt, answers), gold=answers, test_type=r["test_type"],
                                     n_triples=len(sel), tokens=resp.usage.prompt_tokens)
            except Exception as e:
                time.sleep(2 * (attempt + 1)); err = str(e)
        return r["id"], dict(answer="", em=False, error=err, gold=[], test_type=r["test_type"], n_triples=len(sel), tokens=0)

    t0 = time.time()
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for n, (qid, res) in enumerate(ex.map(run, jobs)):
            done[qid] = res
            if n % 50 == 0:
                json.dump(done, open(args.out, "w", encoding="utf-8"))
                print(f"{n}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    json.dump(done, open(args.out, "w", encoding="utf-8"))
    by = {}
    for v in done.values():
        for tt in list(v["test_type"]) + ["ALL"]:
            by.setdefault(tt, []).append(v["em"])
    for tt, xs in by.items():
        print(f"{tt:22s} EM-Hits {np.mean(xs):.4f} n={len(xs)}")
    print("mean prompt tokens", np.mean([v["tokens"] for v in done.values()]))


if __name__ == "__main__":
    main()
