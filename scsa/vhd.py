# -*- coding: utf-8 -*-
"""VHD: Verified Hedged Decoding.

Keeps the hedged-decoding framework (structure prior, path-level hypotheses, expected-coverage selection, top-K fill) and
replaces the answer posterior q(a) by LLM chain verification over a short list of candidates:
  stage 1  enumerate hypotheses: per-seed depth-bounded Dijkstra (D=3); candidates ranked by (seeds covered, path cost);
           relation-path signature of every candidate (per-seed relation sequence of its cheapest path)
  stage 2  (VHD-3 only) relation-path screening: LLM picks k_sig of the top-N_sig signatures -> R-pool
  stage 3  shortlist S: VHD-2 = path-cost top-n_e;  VHD-3 = path-cost top-n_e U R-pool top-n_sig
  stage 4  chain verification: LLM picks up to 3 candidates of S whose evidence chains answer the question
  stage 5  q(a) = (1-eps) * rank weights of the verified picks + eps * path-cost softmax over S
  stage 6  expected-coverage selection with w(z,a) = q(a) * pi(z | a reachable under z), fill with top-K

python vhd.py run --pkl test.pkl --scores scores.pkl --tag gtsqa_s42 --variant vhd2 --cfg cfg_vhd.json --out-metrics m.json --sel sel.pkl
"""
import argparse, json, os, pickle, re, time, threading, concurrent.futures as cf
from collections import defaultdict
import numpy as np
from assemble import bounded_dijkstra, path_triples, top_joint_sketches, fill, evaluate, EPS

PRIOR = [0.74, 0.22, 0.035, 0.004, 0.001]
ID = re.compile(r"\s*\((?:Q|P)\d+\)\s*$")
clean = lambda s: ID.sub("", s).strip()
CACHE_DIR = r"D:\scsa_work\runs\vhd_cache"
os.makedirs(CACHE_DIR, exist_ok=True)


# ----------------------------------------------------------------------------------------------------------------------
# stage 1: hypotheses
# ----------------------------------------------------------------------------------------------------------------------
class Hyps:
    def __init__(self, rec, s, D=3):
        self.rec, self.s, self.D = rec, s, D
        h, t, self.n = rec["h"], rec["t"], len(rec["ent_labels"]); self.seeds = rec["seed_ids"]; self.seed_set = set(self.seeds)
        w = -np.log(s + EPS); adj = [[] for _ in range(self.n)]
        for i in range(len(h)):
            adj[h[i]].append((t[i], i, w[i])); adj[t[i]].append((h[i], i, w[i]))
        self.adj = adj
        # per seed, per depth 1..D
        self.reach = {}; self.par = {}
        for sd in self.seeds:
            for d in range(1, D + 1):
                oc, par = bounded_dijkstra(adj, sd, d, self.n); self.reach[(sd, d)] = oc; self.par[(sd, d)] = par
        need = len(self.seeds)
        info = defaultdict(lambda: {"cost": 0.0, "cov": 0})
        for sd in self.seeds:
            for v, (c, d) in self.reach[(sd, D)].items():
                if v in self.seed_set: continue
                info[v]["cost"] += c; info[v]["cov"] += 1
        self.info = info
        self.ranked = sorted(info, key=lambda v: (-(info[v]["cov"] >= need), -info[v]["cov"], info[v]["cost"]))
        # signatures (over seeds that reach the candidate at depth D)
        self.sig = {}
        groups = defaultdict(list)
        for v in self.ranked:
            sig = []
            for sd in self.seeds:
                oc = self.reach[(sd, D)]
                if v not in oc: sig.append(None); continue
                tids = path_triples(self.par[(sd, D)], v, oc[v][1])[::-1]; seq = []; node = sd
                for i in tids:
                    fwd = h[i] == node
                    seq.append((int(rec["r"][i]), fwd)); node = t[i] if fwd else h[i]
                sig.append(tuple(seq))
            self.sig[v] = tuple(sig); groups[tuple(sig)].append(v)
        self.groups = groups
        self.sig_order = sorted(groups, key=lambda g: (-(info[groups[g][0]]["cov"]), info[groups[g][0]]["cost"]))

    def sig_text(self, sig):
        parts = []
        for sd, seq in zip(self.seeds, sig):
            if seq is None: continue
            s = clean(self.rec["ent_labels"][sd])
            for rid, fwd in seq:
                s += (f" --{clean(self.rec['rel_labels'][rid])}--> " if fwd else f" <--{clean(self.rec['rel_labels'][rid])}-- ")
            parts.append(s + "?")
        return "  &  ".join(parts)

    def chain(self, v, depths=None):
        """triple ids of the cheapest paths seed->v under per-seed depth bounds (default D); None if a seed cannot reach v"""
        out, seen = [], set()
        for j, sd in enumerate(self.seeds):
            d = self.D if depths is None else depths[j]
            oc = self.reach[(sd, d)]
            if v not in oc: return None
            for i in path_triples(self.par[(sd, d)], v, oc[v][1]):
                if i not in seen: seen.add(i); out.append(int(i))
        return out

    def chain_text(self, v):
        r = self.rec; lines = []
        for sd in self.seeds:
            oc = self.reach[(sd, self.D)]
            if v in oc:
                tids = path_triples(self.par[(sd, self.D)], v, oc[v][1])[::-1]
                lines.append(" ; ".join(f"({clean(r['ent_labels'][r['h'][i]])}, {clean(r['rel_labels'][r['r'][i]])}, {clean(r['ent_labels'][r['t'][i]])})" for i in tids))
        return " | ".join(lines)


# ----------------------------------------------------------------------------------------------------------------------
# LLM calls with a JSON cache
# ----------------------------------------------------------------------------------------------------------------------
class LLM:
    def __init__(self, tag, model="deepseek-v4-flash", base_url="https://api.deepseek.com", api_key=None, thinking_flag=True):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key or os.environ.get("DEEPSEEK_API_KEY", "x"), base_url=base_url)
        self.model, self.thinking_flag = model, thinking_flag
        self.path = os.path.join(CACHE_DIR, f"{tag}.json"); self.lock = threading.Lock()
        self.cache = json.load(open(self.path, encoding="utf-8")) if os.path.exists(self.path) else {}
        self.calls = 0

    def ask(self, key, prompt, max_tokens):
        with self.lock:
            if key in self.cache: return self.cache[key]
        for attempt in range(6):
            try:
                kw = dict(model=self.model, messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=max_tokens)
                if self.thinking_flag: kw["extra_body"] = {"thinking": {"type": "disabled"}}
                resp = self.client.chat.completions.create(**kw)
                out = {"text": resp.choices[0].message.content or "", "tokens": int(resp.usage.prompt_tokens)}
                break
            except Exception as e:
                if attempt == 5: out = {"text": "", "tokens": 0, "error": str(e)[:200]}
                else: time.sleep(2 * (attempt + 1))
        with self.lock:
            self.cache[key] = out; self.calls += 1
            if self.calls % 25 == 0: self.save()
        return out

    def save(self):
        tmp = self.path + ".tmp"
        json.dump(self.cache, open(tmp, "w", encoding="utf-8")); os.replace(tmp, self.path)


def parse_nums(txt, n):
    out = []
    for x in re.findall(r"\d+", txt or ""):
        i = int(x)
        if 1 <= i <= n and i not in out: out.append(i)
    return out


def screen_paths(llm, H, n_sig=50, k_sig=5):
    top = H.sig_order[:n_sig]
    if not top: return [], 0
    key = f"R|{H.rec['id']}|{n_sig}|{k_sig}"
    pr = (f"Question: {H.rec['question']}\nBelow are relation paths in a knowledge graph that lead from the question's entities to candidate answers "
          f"(? marks the candidate). Pick the {k_sig} paths most likely to lead to the answer, most likely first. Reply with the numbers only, comma-separated.\n" +
          "\n".join(f"{i+1}. {H.sig_text(g)}" for i, g in enumerate(top)))
    out = llm.ask(key, pr, 60)
    return [top[i - 1] for i in parse_nums(out["text"], len(top))][:k_sig], out["tokens"]


def verify_chains(llm, H, shortlist):
    if not shortlist: return [], 0
    key = f"B|{H.rec['id']}|" + ",".join(map(str, shortlist))
    pb = (f"Question: {H.rec['question']}\nEach candidate below comes with the knowledge-graph evidence chain that connects it to the question's entities "
          f"(triples are (subject, relation, object)). Pick the 3 candidates whose chains best answer the question, best first. Reply with the numbers only, comma-separated.\n" +
          "\n".join(f"{i+1}. {clean(H.rec['ent_labels'][v])}: {H.chain_text(v)}" for i, v in enumerate(shortlist)))
    out = llm.ask(key, pb, 40)
    return [shortlist[i - 1] for i in parse_nums(out["text"], len(shortlist))][:3], out["tokens"]


def shortlist_for(H, variant, n_e, rpool, n_sig_pool=10):
    S = list(H.ranked[:n_e])
    if variant == "vhd3":
        for v in rpool[:n_sig_pool]:
            if v not in S: S.append(v)
    return S


def rpool_from(H, picked_sigs):
    pool = []
    for g in picked_sigs: pool += H.groups.get(g, [])
    return sorted(set(pool), key=lambda v: H.info[v]["cost"])


# ----------------------------------------------------------------------------------------------------------------------
# stages 5-6: posterior and assembly
# ----------------------------------------------------------------------------------------------------------------------
def posterior(H, S, picks, rho=1.0, eps=0.2, tau=1.0):
    if not S: return {}
    costs = np.array([H.info[v]["cost"] for v in S]); pc = np.exp(-(costs - costs.min()) / tau); pc /= pc.sum()
    u = np.zeros(len(S))
    for rnk, v in enumerate(picks):
        if v in S: u[S.index(v)] = np.exp(-rho * rnk)
    if u.sum() > 0: u /= u.sum()
    else: eps = 1.0
    q = (1 - eps) * u + eps * pc
    return {v: float(x) for v, x in zip(S, q)}


def assemble_vhd(H, q, k_sketch=5, m=5, budget=100):
    seeds = H.seeds; n_seed = len(seeds)
    combos = top_joint_sketches(np.array([PRIOR] * n_seed), k_sketch)
    combos = [(tuple(min(d, H.D) for d in depths), p) for depths, p in combos]
    if tuple([H.D] * n_seed) not in [c[0] for c in combos]:
        combos.append((tuple([H.D] * n_seed), float(np.prod([PRIOR[H.D - 1]] * n_seed))))
    answers = sorted(q, key=lambda v: -q[v])[:m]
    hyps = []
    for a in answers:
        avail = []
        for depths, pz in combos:
            tr = H.chain(a, depths)
            if tr: avail.append((pz, tr))
        if not avail:
            continue
        Z = sum(pz for pz, _ in avail)
        for pz, tr in avail:
            hyps.append((q[a] * pz / Z, tr))
    gain = defaultdict(float)
    for wt, tr in hyps:
        for tid in tr: gain[tid] += wt / len(tr)
    order = [int(tid) for tid, _ in sorted(gain.items(), key=lambda kv: -kv[1])]
    return order[:budget]


# ----------------------------------------------------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------------------------------------------------
def run(args):
    recs = [r for r in pickle.load(open(args.pkl, "rb")) if (r["gold_mask"].sum() > 0 or args.include_nogold) and r["seed_ids"]]
    if args.limit: recs = recs[: args.limit]
    scores = pickle.load(open(args.scores, "rb"))
    rank_scores = pickle.load(open(args.rank_scores, "rb")) if args.rank_scores else None
    cfg = json.load(open(args.cfg)) if args.cfg else {}
    llm = LLM(args.tag, model=args.model, base_url=args.base_url, api_key=args.api_key, thinking_flag=not args.no_thinking_flag)
    ks = args.ks; t0 = time.time()

    def stage_llm(r):
        H = Hyps(r, scores[r["id"]])
        res = {"id": r["id"], "n_cand": len(H.ranked), "n_sig": len(H.sig_order)}
        rpool, tokR = [], 0
        if args.variant == "vhd3":
            picked, tokR = screen_paths(llm, H, args.n_sig, args.k_sig); rpool = rpool_from(H, picked)
        if rank_scores is not None:
            # stacking: the path-aligned ranker supplies the path-cost part of the shortlist; chains/text still from the base scorer
            Hr = Hyps(r, rank_scores[r["id"]]); S = [v for v in Hr.ranked[: args.n_e] if v in H.info]
            if args.variant == "vhd3":
                for v in rpool[: args.n_sig_pool]:
                    if v not in S: S.append(v)
        else:
            S = shortlist_for(H, args.variant, args.n_e, rpool, args.n_sig_pool)
        picks, tokB = verify_chains(llm, H, S)
        ans = set(r["answer_ids"])
        res.update(dict(S=S, picks=picks, tokR=tokR, tokB=tokB, pc_hit10=any(v in ans for v in H.ranked[:10]), S_hit=any(v in ans for v in S),
                        rpool_hit=any(v in ans for v in rpool[:args.n_sig_pool]), v_hit1=bool(picks and picks[0] in ans), v_hit3=any(v in ans for v in picks)))
        return res

    out = {}
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for i, res in enumerate(ex.map(stage_llm, recs)):
            out[res["id"]] = res
            if (i + 1) % 100 == 0: print(f"  llm stages {i+1}/{len(recs)} {time.time()-t0:.0f}s", flush=True)
    llm.save()
    # assembly + evaluation
    sel = pickle.load(open(args.sel, "rb")) if (args.sel and os.path.exists(args.sel)) else {}
    agg = defaultdict(lambda: defaultdict(list)); cls_agg = defaultdict(lambda: defaultdict(list))
    for r in recs:
        res = out[r["id"]]; H = Hyps(r, scores[r["id"]]); s = scores[r["id"]]
        d = sel.setdefault(r["id"], {})
        for k in ks:
            c = cfg.get(str(k), cfg.get("default", {"rho": 1.0, "eps": 0.2, "m": 5}))
            q = posterior(H, res["S"], res["picks"], rho=c["rho"], eps=c["eps"], tau=1.0)
            order = assemble_vhd(H, q, k_sketch=5, m=c["m"], budget=k)
            chosen = fill(order, s, k); d[(args.sel_key or args.variant, k)] = chosen
            if r["gold_mask"].sum() == 0:
                continue
            mtr = evaluate(r, chosen, k)
            n = len(r["seed_ids"]); cl = "1seed" if n == 1 else ("2seed" if n == 2 else "3+seed")
            for tt in list(r["test_type"]) + ["ALL"]:
                for mk, mv in mtr.items():
                    if mv is not None: agg[(k, tt)][mk].append(mv)
            cls_agg[(k, cl)]["recall"].append(mtr["recall"])
    if args.sel:
        pickle.dump(sel, open(args.sel, "wb"), protocol=4)
    metrics = {"variant": args.variant, "n": len(recs), "cfg": cfg, "n_e": args.n_e, "n_sig": args.n_sig, "k_sig": args.k_sig,
               "llm": {"tokR_mean": float(np.mean([o["tokR"] for o in out.values()])), "tokB_mean": float(np.mean([o["tokB"] for o in out.values()])),
                       "pc_hit10": float(np.mean([o["pc_hit10"] for o in out.values()])), "S_hit": float(np.mean([o["S_hit"] for o in out.values()])),
                       "rpool_hit": float(np.mean([o["rpool_hit"] for o in out.values()])), "v_hit1": float(np.mean([o["v_hit1"] for o in out.values()])),
                       "v_hit3": float(np.mean([o["v_hit3"] for o in out.values()])), "S_size": float(np.mean([len(o["S"]) for o in out.values()]))},
               "by_split": {f"{k}|{tt}": {mk: float(np.mean(v)) for mk, v in d.items()} for (k, tt), d in agg.items()},
               "by_class": {f"{k}|{cl}": float(np.mean(d["recall"])) for (k, cl), d in cls_agg.items()},
               "stages": {str(qid): {"S": [int(v) for v in o["S"]], "picks": [int(v) for v in o["picks"]], "tokR": int(o["tokR"]), "tokB": int(o["tokB"])} for qid, o in out.items()}}
    json.dump(metrics, open(args.out_metrics, "w"), indent=1)
    L = metrics["llm"]
    print(f"[{args.tag} {args.variant}] n={len(recs)} S_size {L['S_size']:.1f} | path-cost hit@10 {L['pc_hit10']:.3f} | shortlist hit {L['S_hit']:.3f} | verified hit@1 {L['v_hit1']:.3f} hit@3 {L['v_hit3']:.3f} | tokens R {L['tokR_mean']:.0f} B {L['tokB_mean']:.0f}")
    for k in ks:
        d = metrics["by_split"].get(f"{k}|ALL", {})
        print(f"  K={k:3d} recall {d.get('recall', 0):.3f} ansR {d.get('ans_recall', 0):.3f} | " + " ".join(f"{tt[:12]}={metrics['by_split'].get(f'{k}|{tt}', {}).get('recall', 0):.3f}" for tt in ("in_distribution", "unseen_relation_type", "unseen_graph_type") if f"{k}|{tt}" in metrics["by_split"]) +
              " | " + " ".join(f"{cl}={metrics['by_class'].get(f'{k}|{cl}', 0):.3f}" for cl in ("1seed", "2seed", "3+seed")))
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--pkl", required=True); ap.add_argument("--scores", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--variant", choices=["vhd2", "vhd3"], default="vhd2")
    ap.add_argument("--n_e", type=int, default=20); ap.add_argument("--n_sig", type=int, default=50); ap.add_argument("--k_sig", type=int, default=5); ap.add_argument("--n_sig_pool", type=int, default=10)
    ap.add_argument("--cfg", default=None); ap.add_argument("--ks", nargs="+", type=int, default=[25, 50, 100])
    ap.add_argument("--out-metrics", required=True); ap.add_argument("--sel", default=None)
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--include-nogold", action="store_true", help="also decode questions without reference evidence (full-test reader runs)")
    ap.add_argument("--model", default="deepseek-v4-flash"); ap.add_argument("--base-url", default="https://api.deepseek.com"); ap.add_argument("--api-key", default=None)
    ap.add_argument("--no-thinking-flag", action="store_true")
    ap.add_argument("--rank-scores", default=None, help="scores of the path-aligned ranker: its top-n_e candidates replace the path-cost part of the shortlist (stacking)")
    ap.add_argument("--sel-key", default=None, help="strategy name used in the selection pickle (default: variant)")
    run(ap.parse_args())
