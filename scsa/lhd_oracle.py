# -*- coding: utf-8 -*-
"""E13 step 0: how much is learnable by per-question hypothesis weights?
 (A) per-question best of the fixed variants {topk, star, mix, ecd, vhd} (existing selections)
 (B) weight-space grid oracle: hypothesis superset = top-5 prior structures (depth capped at 3) + uniform depth 3,
     m=20 candidates per structure; weights w = prior^{use} * softmax(-cost/tau) over the k first structures and m
     first candidates; per-question best over the grid (k, m, tau)
 (C) LHD ceiling: all weight on hypotheses whose answer is a reference answer (any w could at best do this)
python lhd_oracle.py --pkl test.pkl --scores scores.pkl --sel final2_s42_sel.pkl --sel-vhd sel_vhd_s42.pkl --out oracle.json
"""
import argparse, json, pickle, time, concurrent.futures as cf
from collections import defaultdict
import numpy as np
from assemble import fill, evaluate, top_joint_sketches
from vhd import Hyps, PRIOR

KS = (25, 50, 100)
GRID_K = (1, 3, 6, "u3")          # number of prior structures used ("u3" = uniform depth-3 only, i.e. Star-like)
GRID_M = (3, 5, 10, 20)
GRID_T = (0.3, 1.0, 3.0)
_G = {}


N_PRIOR = 5  # number of prior depth vectors kept in the hypothesis superset (uniform depth-3 always added)


def structures(n_seed, D=3, k=None):
    if k is None:
        k = N_PRIOR
    combos = top_joint_sketches(np.array([PRIOR] * n_seed), k)
    out = []
    for depths, pz in combos:
        z = tuple(min(d, D) for d in depths)
        if z not in [o[0] for o in out]:
            out.append((z, float(pz)))
    u = tuple([D] * n_seed)
    if u not in [o[0] for o in out]:
        out.append((u, float(np.prod([PRIOR[D - 1]] * n_seed))))
    return out


def hyps_for(H, z, m):
    """candidates under structure z ranked by (seeds covered, total cost); returns list of (a, cost, triples)"""
    info = defaultdict(lambda: [0.0, 0])
    for j, sd in enumerate(H.seeds):
        for v, (c, d) in H.reach[(sd, z[j])].items():
            if v in H.seed_set: continue
            info[v][0] += c; info[v][1] += 1
    need = len(H.seeds)
    ranked = sorted(info, key=lambda v: (-(info[v][1] >= need), -info[v][1], info[v][0]))
    out = []
    for v in ranked:
        tr = H.chain(v, z)
        if tr: out.append((v, info[v][0], tr))
        if len(out) >= m: break
    return out


def greedy(hyps_w):
    gain = defaultdict(float)
    for w, tr in hyps_w:
        for tid in tr: gain[tid] += w / len(tr)
    return [int(t) for t, _ in sorted(gain.items(), key=lambda kv: -kv[1])]


def init(pkl, scores):
    _G["recs"] = {r["id"]: r for r in pickle.load(open(pkl, "rb"))}
    _G["scores"] = pickle.load(open(scores, "rb"))


def work(qid):
    rec = _G["recs"][qid]; s = _G["scores"][qid]
    H = Hyps(rec, s, D=3)
    Z = structures(len(H.seeds))
    per_z = {z: hyps_for(H, z, max(GRID_M)) for z, _ in Z}
    ans = set(rec["answer_ids"])
    res = {"grid": {}, "ceil": {}}
    for kk in GRID_K:
        zs = [(tuple([3] * len(H.seeds)), 1.0)] if kk == "u3" else Z[:kk]
        for m in GRID_M:
            for tau in GRID_T:
                hw = []
                for z, pz in zs:
                    hy = per_z[z][:m]
                    if not hy: continue
                    c = np.array([h[1] for h in hy]); wa = np.exp(-(c - c.min()) / tau); wa /= wa.sum()
                    for (a, _, tr), pa in zip(hy, wa): hw.append((pz * pa, tr))
                order = greedy(hw)
                for K in KS:
                    res["grid"][f"{kk}|{m}|{tau}|{K}"] = evaluate(rec, fill(order, s, K), K)["recall"]
    # ceiling: uniform weight on answer hypotheses (all structures, full m=20 lists)
    hw = [(1.0, tr) for z, _ in Z for (a, _, tr) in per_z[z] if a in ans]
    order = greedy(hw) if hw else []
    for K in KS:
        res["ceil"][str(K)] = evaluate(rec, fill(order, s, K), K)["recall"]
    res["n_hyps"] = sum(len(v) for v in per_z.values())
    res["ans_in_hyps"] = bool(hw)
    return qid, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--scores", required=True)
    ap.add_argument("--sel", default=None); ap.add_argument("--sel-vhd", default=None)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    recs = [r for r in pickle.load(open(args.pkl, "rb")) if r["gold_mask"].sum() > 0 and r["seed_ids"]]
    sel = pickle.load(open(args.sel, "rb")) if args.sel else {}; selv = pickle.load(open(args.sel_vhd, "rb")) if args.sel_vhd else {}
    splits = ["ALL", "in_distribution", "unseen_relation_type", "unseen_graph_type"]
    t0 = time.time()
    # (A)
    A = defaultdict(lambda: defaultdict(list))
    for r in recs:
        if r["id"] not in sel: continue
        tts = list(r["test_type"]) + ["ALL"]
        for K in KS:
            vals = {st: evaluate(r, sel[r["id"]][(st, K)], K)["recall"] for st in ("topk", "star", "mix", "ecd")}
            if r["id"] in selv and ("vhd3", K) in selv[r["id"]]:
                vals["vhd"] = evaluate(r, selv[r["id"]][("vhd3", K)], K)["recall"]
            for tt in tts:
                for st, v in vals.items(): A[(K, tt)][st].append(v)
                A[(K, tt)]["best_fixed_nov"].append(max(vals[s] for s in ("star", "mix", "ecd")))
                A[(K, tt)]["best_fixed"].append(max(vals.values()))
    print("== (A) per-question best of fixed variants")
    for K in KS:
        for tt in splits:
            d = A[(K, tt)]
            if not d: continue
            print(f"K={K:3d} {tt:20s} n={len(d['star']):4d} " + " ".join(f"{st}={np.mean(d[st]):.3f}" for st in ("topk", "star", "mix", "ecd", "vhd", "best_fixed_nov", "best_fixed") if st in d))
    # (B)/(C)
    out = {}
    with cf.ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.pkl, args.scores)) as ex:
        for i, (qid, res) in enumerate(ex.map(work, [r["id"] for r in recs], chunksize=8)):
            out[qid] = res
            if i % 200 == 0: print(f"{i}/{len(recs)} {time.time()-t0:.0f}s", flush=True)
    byid = {r["id"]: r for r in recs}
    print("== (B) weight-space grid oracle and (C) LHD ceiling")
    summary = {}
    for K in KS:
        for tt in splits:
            ids = [q for q in out if tt == "ALL" or tt in byid[q]["test_type"]]
            if not ids: continue
            cfgs = sorted({k.rsplit("|", 1)[0] for k in out[ids[0]]["grid"] if k.endswith(f"|{K}")})
            per_cfg = {c: np.mean([out[q]["grid"][f"{c}|{K}"] for q in ids]) for c in cfgs}
            best_cfg = max(per_cfg, key=per_cfg.get)
            best_q = np.mean([max(out[q]["grid"][f"{c}|{K}"] for c in cfgs) for q in ids])
            ceil = np.mean([out[q]["ceil"][str(K)] for q in ids])
            A_best = np.mean(A[(K, tt)]["best_fixed"]) if A[(K, tt)] else float("nan"); star = np.mean(A[(K, tt)]["star"]) if A[(K, tt)] else float("nan")
            summary[f"{K}|{tt}"] = dict(n=len(ids), star=float(star), best_single_cfg=best_cfg, best_single_cfg_recall=float(per_cfg[best_cfg]),
                                       per_question_grid_oracle=float(best_q), fixed_variants_oracle=float(A_best), lhd_ceiling=float(ceil),
                                       ans_in_hyps=float(np.mean([out[q]["ans_in_hyps"] for q in ids])))
            print(f"K={K:3d} {tt:20s} star={star:.3f} best single cfg {best_cfg}={per_cfg[best_cfg]:.3f} | grid oracle={best_q:.3f} | fixed-variant oracle={A_best:.3f} | LHD ceiling={ceil:.3f} | answer in hyps={summary[f'{K}|{tt}']['ans_in_hyps']:.3f}")
    json.dump({"summary": summary, "per_question": out, "A": {f"{K}|{tt}": {st: float(np.mean(v)) for st, v in A[(K, tt)].items()} for K in KS for tt in splits if A[(K, tt)]}},
              open(args.out, "w"), indent=1)
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
