# -*- coding: utf-8 -*-
"""E13: hypothesis superset + features for learned hedged decoding (LHD).

Per question: structures Z = top-5 prior depth vectors (capped at 3) + uniform depth 3; per structure the m cheapest
candidates (by seeds covered, then total path cost); hypothesis = (z, a, chain triples, features, label).
Features are graph/score-based only (no relation text) so that they transfer to unseen relations.
python lhd_build.py --pkl shard.pkl --scores scores.pkl --out feats.pkl [--m 20 --workers 8]
"""
import argparse, pickle, time, concurrent.futures as cf
from collections import defaultdict
import numpy as np
from assemble import EPS
from vhd import Hyps
from lhd_oracle import structures, hyps_for

_G = {}
HYP_FEATS = ["log_pz", "mean_depth_bound", "is_uniform3", "cost", "gap_in_z", "gap_global", "rank_in_z", "cov", "chain_len", "len_per_depth",
             "log_deg", "struct_freq", "score_mean", "score_min", "score_max", "overlap_leaders", "overlap_same_z", "sig_group_share", "depth_used"]
Q_FEATS = ["n_seed", "log_edges", "log_cands", "ambiguity", "entropy_top20", "gap_top2", "n_sig_top20", "n_hyps"]
# optional answer-posterior features from a second scorer (path-aligned ranker): appended to every hypothesis / question
R_FEATS = ["rk_log_rank", "rk_top10", "rk_top20", "rk_gap", "rk_prob"]
RQ_FEATS = ["rk_entropy_top20", "rk_agree_top1"]


def init(pkl, scores, rank=None, n_prior=5):
    _G["recs"] = {r["id"]: r for r in pickle.load(open(pkl, "rb"))}
    _G["scores"] = pickle.load(open(scores, "rb"))
    _G["rank"] = pickle.load(open(rank, "rb")) if rank else None
    _G["n_prior"] = n_prior


def hyps_union(H, z, m, extra):
    """candidates under structure z: the m cheapest (base scorer, by seeds covered then total cost) UNION the given extra candidates
    (e.g. the ranker's top-m); returns list of (a, cost, triples, rank_in_z)"""
    info = defaultdict(lambda: [0.0, 0])
    for j, sd in enumerate(H.seeds):
        for v, (c, d) in H.reach[(sd, z[j])].items():
            if v in H.seed_set: continue
            info[v][0] += c; info[v][1] += 1
    need = len(H.seeds)
    ranked = sorted(info, key=lambda v: (-(info[v][1] >= need), -info[v][1], info[v][0]))
    pos = {v: i for i, v in enumerate(ranked)}
    chosen = []; out = []
    for v in ranked:
        tr = H.chain(v, z)
        if tr: out.append((v, info[v][0], tr, pos[v])); chosen.append(v)
        if len(out) >= m: break
    for v in extra:
        if v in pos and v not in chosen:
            tr = H.chain(v, z)
            if tr: out.append((v, info[v][0], tr, pos[v])); chosen.append(v)
    return out


def work(args):
    qid, m = args
    rec = _G["recs"][qid]; s = _G["scores"][qid]
    H = Hyps(rec, s, D=3)
    n_seed = len(H.seeds); ans = set(rec["answer_ids"])
    deg = np.bincount(np.concatenate([rec["h"], rec["t"]]), minlength=len(rec["ent_labels"]))
    Z = structures(n_seed, k=_G.get("n_prior", 5))
    extra = []
    if _G.get("rank") is not None and qid in _G["rank"]:
        Hr0 = Hyps(rec, _G["rank"][qid], D=3); extra = Hr0.ranked[:m]
    per_z = {z: [(a, c, tr) for a, c, tr, _ in hyps_union(H, z, m, extra)] for z, _ in Z} if extra else {z: hyps_for(H, z, m) for z, _ in Z}
    rank_in_z = {z: {a: r for a, _, _, r in hyps_union(H, z, m, extra)} for z, _ in Z} if extra else None
    all_costs = [c for v in per_z.values() for (_, c, _) in v]
    gmin = min(all_costs) if all_costs else 0.0
    appear = defaultdict(int)
    for v in per_z.values():
        for a, _, _ in v: appear[a] += 1
    # leaders: 3 globally cheapest hypotheses' triples
    leaders = sorted([(c, tr) for v in per_z.values() for (_, c, tr) in v], key=lambda x: x[0])[:3]
    lead_set = set(t for _, tr in leaders for t in tr)
    n_cands = len(H.ranked)
    # ranker posterior features
    rk = None
    if _G.get("rank") is not None and qid in _G["rank"]:
        Hr = Hyps(rec, _G["rank"][qid], D=3)
        top_r = Hr.ranked[:20]
        cr = np.array([Hr.info[v]["cost"] for v in top_r]) if top_r else np.zeros(1)
        pr = np.exp(-(cr - cr.min())); pr /= pr.sum()
        rk = dict(order={v: i for i, v in enumerate(Hr.ranked)}, info=Hr.info, cmin=float(cr.min()) if top_r else 0.0,
                  prob={v: float(p) for v, p in zip(top_r, pr)}, ent=float(-(pr * np.log(pr + 1e-12)).sum()),
                  agree=float(bool(top_r) and bool(H.ranked) and top_r[0] == H.ranked[0]))
    hyps = []
    for zi, (z, pz) in enumerate(Z):
        hy = per_z[z]
        if not hy: continue
        zmin = min(c for _, c, _ in hy)
        sets = [set(tr) for _, _, tr in hy]
        for rank, (a, c, tr) in enumerate(hy):
            rpos = rank_in_z[z][a] if rank_in_z is not None else rank
            st = sets[rank]
            others = [len(st & o) / len(st | o) for j, o in enumerate(sets) if j != rank]
            cov = sum(1 for j, sd in enumerate(H.seeds) if a in H.reach[(sd, z[j])])
            dused = np.mean([H.reach[(sd, z[j])][a][1] / z[j] for j, sd in enumerate(H.seeds) if a in H.reach[(sd, z[j])]])
            sc = s[np.array(tr)]
            grp = H.groups.get(H.sig.get(a), [])
            f = [np.log(pz + 1e-9), float(np.mean(z)), float(z == tuple([3] * n_seed)), c, c - zmin, c - gmin, min(rpos, 3 * m) / m, cov / n_seed, len(tr), len(tr) / max(1, sum(z)),
                 np.log1p(deg[a]), appear[a] / len(Z), float(sc.mean()), float(sc.min()), float(sc.max()), len(st & lead_set) / len(st),
                 float(np.mean(others)) if others else 0.0, len(grp) / max(1, n_cands), float(dused)]
            if rk is not None:
                r_ = rk["order"].get(a, 999)
                f += [np.log1p(r_), float(r_ < 10), float(r_ < 20), (rk["info"][a]["cost"] - rk["cmin"]) if a in rk["info"] else 20.0, rk["prob"].get(a, 0.0)]
            hyps.append(dict(z=zi, a=int(a), tids=[int(t) for t in tr], feats=np.array(f, dtype=np.float32), label=int(a in ans)))
    # question-level
    top = H.ranked[:20]
    costs = np.array([H.info[v]["cost"] for v in top]) if top else np.zeros(1)
    p = np.exp(-(costs - costs.min())); p /= p.sum(); ent = float(-(p * np.log(p + 1e-12)).sum())
    gap2 = float(costs[1] - costs[0]) if len(costs) > 1 else 0.0
    best_per_z = {z: per_z[z][0][0] for z, _ in Z if per_z[z]}
    amb = len(set(best_per_z.values()))
    nsig = len({H.sig[v] for v in top if v in H.sig})
    qf = np.array([n_seed, np.log1p(len(rec["h"])), np.log1p(n_cands), amb, ent, gap2, nsig, len(hyps)] + ([rk["ent"], rk["agree"]] if rk is not None else []), dtype=np.float32)
    gold = np.nonzero(rec["gold_mask"])[0]
    return qid, dict(hyps=hyps, qfeats=qf, gold=[int(i) for i in gold], n_gold=int(len(gold)), n_edges=int(len(rec["h"])),
                     ans_in_hyps=any(h["label"] for h in hyps), test_type=list(rec.get("test_type") or []), n_seed=n_seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--scores", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--m", type=int, default=20); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rank-scores", default=None, help="scores of the path-aligned ranker (adds answer-posterior features)")
    ap.add_argument("--n-prior", type=int, default=5, help="prior structures kept in the superset (uniform depth-3 always added)")
    ap.add_argument("--include-nogold", action="store_true", help="also build hypotheses for questions without reference evidence (full-test reader runs)")
    args = ap.parse_args()
    recs = pickle.load(open(args.pkl, "rb")); scores = pickle.load(open(args.scores, "rb"))
    ids = [r["id"] for r in recs if (r["gold_mask"].sum() > 0 or args.include_nogold) and r["seed_ids"] and r["id"] in scores and len(scores[r["id"]]) > 0]
    del recs, scores
    out = {}; t0 = time.time()
    with cf.ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.pkl, args.scores, args.rank_scores, args.n_prior)) as ex:
        for i, (qid, res) in enumerate(ex.map(work, [(q, args.m) for q in ids], chunksize=16)):
            out[qid] = res
            if i % 500 == 0: print(f"{i}/{len(ids)} {time.time()-t0:.0f}s", flush=True)
    pickle.dump(out, open(args.out, "wb"), protocol=4)
    print(f"{args.out}: {len(out)} questions | hyps/q {np.mean([len(v['hyps']) for v in out.values()]):.1f} | answer in hyps {np.mean([v['ans_in_hyps'] for v in out.values()]):.3f} | {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
