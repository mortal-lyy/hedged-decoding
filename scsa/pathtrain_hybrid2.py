# -*- coding: utf-8 -*-
"""E12 follow-up (structure-hedged hybrid): the chain-trained scorer supplies the ANSWER POSTERIOR, the base scorer supplies paths
and the top-K fill — the LLM-free analogue of VHD's division of labour.
  q(a) = softmax(-C_rank(a)/tau) over the m cheapest candidates of the ranker (Hyps, D=3)
  w(z,a) = q(a) * pi(z | a reachable under z) over top-5 prior structures (capped at 3) + uniform depth 3 (as in VHD)
  Pi(z,a) from the base scorer; expected-coverage greedy; top-K fill with base scores
python pathtrain_hybrid2.py --pkl X.pkl --base sb.pkl --rankers chain=s.pkl ... --grid --out res.json [--cfg m,tau --sel out.pkl --ref-sel --ref-vhd]
"""
import argparse, json, pickle, time, concurrent.futures as cf
from collections import defaultdict
import numpy as np
from assemble import fill, evaluate, top_joint_sketches
from vhd import Hyps, PRIOR
from lhd_train import cls

_G = {}
KS = (25, 50, 100)
GRID_M = (3, 5, 10, 20); GRID_T = (0.3, 1.0, 3.0)


def init(pkl, base, rankers):
    _G["recs"] = {r["id"]: r for r in pickle.load(open(pkl, "rb"))}
    _G["base"] = pickle.load(open(base, "rb"))
    _G["rank"] = {n: pickle.load(open(p, "rb")) for n, p in rankers}


def combos_for(n_seed, D=3):
    combos = top_joint_sketches(np.array([PRIOR] * n_seed), 5)
    combos = [(tuple(min(d, D) for d in depths), p) for depths, p in combos]
    if tuple([D] * n_seed) not in [c[0] for c in combos]:
        combos.append((tuple([D] * n_seed), float(np.prod([PRIOR[D - 1]] * n_seed))))
    return combos


def assemble(Hp, Hr, m, tau, combos):
    cands = Hr.ranked[:m]
    if not cands: return []
    c = np.array([Hr.info[v]["cost"] for v in cands]); q = np.exp(-(c - c.min()) / tau); q /= q.sum()
    gain = defaultdict(float)
    for a, qa in zip(cands, q):
        avail = []
        for depths, pz in combos:
            tr = Hp.chain(a, depths)
            if tr: avail.append((pz, tr))
        if not avail: continue
        Z = sum(pz for pz, _ in avail)
        for pz, tr in avail:
            for t in tr: gain[t] += qa * pz / Z / len(tr)
    return [int(t) for t, _ in sorted(gain.items(), key=lambda kv: -kv[1])]


def work(args):
    qid, grid, cfg = args
    rec = _G["recs"][qid]; sb = _G["base"][qid]; Hb = Hyps(rec, sb, D=3); combos = combos_for(len(Hb.seeds)); res = {}
    settings = [(m, t) for m in GRID_M for t in GRID_T] if grid else [cfg]
    for m, t in settings:
        order = assemble(Hb, Hb, m, t, combos)
        res[f"base|{m}|{t}"] = {K: evaluate(rec, fill(order, sb, K), K)["recall"] for K in KS}
    for name, sc in _G["rank"].items():
        Hr = Hyps(rec, sc[qid], D=3)
        for m, t in settings:
            order = assemble(Hb, Hr, m, t, combos)
            res[f"{name}|{m}|{t}"] = {K: evaluate(rec, fill(order, sb, K), K)["recall"] for K in KS}
            if not grid: res[f"{name}|{m}|{t}"]["sel"] = {K: fill(order, sb, K) for K in KS}
    return qid, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--base", required=True); ap.add_argument("--rankers", nargs="+", required=True)
    ap.add_argument("--grid", action="store_true"); ap.add_argument("--cfg", default="5,1.0"); ap.add_argument("--out", required=True)
    ap.add_argument("--sel", default=None); ap.add_argument("--ref-sel", default=None); ap.add_argument("--ref-vhd", default=None); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--include-nogold", action="store_true", help="also decode questions without reference evidence (for full-test reader runs); metrics use gold questions only")
    args = ap.parse_args()
    rankers = [tuple(x.split("=", 1)) for x in args.rankers]
    cfg = (int(args.cfg.split(",")[0]), float(args.cfg.split(",")[1]))
    allrecs = [r for r in pickle.load(open(args.pkl, "rb")) if (r["gold_mask"].sum() > 0 or args.include_nogold) and r["seed_ids"]]
    recs = [r for r in allrecs if r["gold_mask"].sum() > 0]; byid = {r["id"]: r for r in recs}
    out = {}; t0 = time.time(); sels_all = {}
    with cf.ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.pkl, args.base, rankers)) as ex:
        for i, (qid, res) in enumerate(ex.map(work, [(r["id"], args.grid, cfg) for r in allrecs], chunksize=8)):
            if qid in byid: out[qid] = res
            if not args.grid: sels_all[qid] = res
            if i % 400 == 0: print(f"{i}/{len(allrecs)} {time.time()-t0:.0f}s", flush=True)
    settings = [k for k in next(iter(out.values()))]
    summary = {}
    splits = ("ALL", "in_distribution", "unseen_relation_type", "unseen_graph_type") if not args.grid else ("ALL",)
    for tt in splits:
        ids = [q for q in out if tt == "ALL" or tt in byid[q]["test_type"]]
        if not ids: continue
        print(f"== {tt} n={len(ids)}")
        for st in settings:
            v = {K: float(np.mean([out[q][st][K] for q in ids])) for K in KS}; summary[f"{st}|{tt}"] = v
            print(f"  {st:20s} " + "/".join(f"{v[K]:.3f}" for K in KS))
    if not args.grid:
        ref = pickle.load(open(args.ref_sel, "rb")) if args.ref_sel else {}; refv = pickle.load(open(args.ref_vhd, "rb")) if args.ref_vhd else {}
        rng = np.random.default_rng(0)
        for st in settings:
            if st.startswith("base"): continue
            for K in KS:
                for b, src, key in (("star", ref, "star"), ("ecd", ref, "ecd"), ("vhd", refv, "vhd3")):
                    pair = [(out[q][st][K], evaluate(byid[q], src[q][(key, K)], K)["recall"]) for q in out if q in src and (key, K) in src[q]]
                    if not pair: continue
                    d = np.array([x - y for x, y in pair]); boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
                    summary[f"{st}|{K}|vs_{b}"] = [float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
                    print(f"  {st} K={K} vs {b}: {d.mean():+.3f} [{np.percentile(boots, 2.5):+.3f}, {np.percentile(boots, 97.5):+.3f}]")
            byc = defaultdict(list)
            for q in out: byc[cls(byid[q])].append(out[q][st][50])
            summary[f"{st}|class50"] = {c: float(np.mean(v)) for c, v in byc.items()}
            print(f"  {st} class@50: " + " ".join(f"{c}={np.mean(v):.3f}" for c, v in sorted(byc.items())))
        if args.sel:
            sels = {q: {("hyb", K): sels_all[q][settings[-1]]["sel"][K] for K in KS} for q in sels_all}
            pickle.dump(sels, open(args.sel, "wb"), protocol=4)
    json.dump(summary, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
