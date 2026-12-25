# -*- coding: utf-8 -*-
"""A2: proxy quality of the coverage objective.

F(T) = sum_h w_h |T cap Pi_h| / |Pi_h|, with w = model weights renormalized after the inclusion mask.
Proposition 1 says F(T) >= P(complete chain) for a deterministic T and any prior w over hypotheses.
We report both, per selector (lhd / fixed / topk / ecd / vhd), and the gap distribution.

python p1_proxy.py
"""
import argparse, json, pickle
from collections import defaultdict
import numpy as np
import torch
from assemble import fill, evaluate
from lhd_train import LHD, include_mask

KS = (25, 50, 100)


def F_of(T, hyps, w):
    """weighted normalized coverage. T: iterable of triple ids. w: normalized np array over hyps."""
    Ts = set(int(x) for x in T)
    f = 0.0
    for hi, h in enumerate(hyps):
        tr = h["tids"]
        f += w[hi] * (sum(1 for t in tr if t in Ts) / len(tr))
    return f


def P_of(T, hyps, w):
    """P(true chain complete): mass on hypotheses fully contained in T. Splits gold-answer vs any hypothesis."""
    Ts = set(int(x) for x in T)
    pg = pa = 0.0
    for hi, h in enumerate(hyps):
        if all(t in Ts for t in h["tids"]):
            pa += w[hi]
            if h["label"] == 1:
                pg += w[hi]
    return pg, pa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default=r"D:\scsa_work\runs\lhd\featsU_test_s42.pkl")
    ap.add_argument("--scores", default=r"D:\scsa_work\runs\scores_full_gte_test_s42.pkl")
    ap.add_argument("--ckpt", default=r"D:\scsa_work\runs\lhd\lhdU_s42.pt")
    ap.add_argument("--sel", default=r"D:\scsa_work\runs\lhd\sel_lhdU_s42.pkl")
    ap.add_argument("--ref", default=r"D:\scsa_work\runs\final2_s42_sel.pkl")
    ap.add_argument("--ref-vhd", default=r"D:\scsa_work\runs\sel_vhd_s42.pkl")
    ap.add_argument("--out", default=r"D:\scsa_work\runs\ext\p1_proxy_s42.json")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    feats = pickle.load(open(args.feats, "rb"))
    scores = pickle.load(open(args.scores, "rb"))
    sel = pickle.load(open(args.sel, "rb"))
    ref = pickle.load(open(args.ref, "rb")) if args.ref else {}
    refv = pickle.load(open(args.ref_vhd, "rb")) if args.ref_vhd else {}

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = LHD(len(ck["mu"]), len(ck["qmu"]), ck["hid"], ck["use_temp"], ck.get("structured", False))
    model.load_state_dict(ck["state"]); model.eval()
    mu, sd, qmu, qsd = [torch.from_numpy(ck[k]) for k in ("mu", "sd", "qmu", "qsd")]
    eps = ck.get("eps", 0.01)

    qids = [q for q in feats if q in scores and feats[q]["hyps"]]
    if args.limit:
        qids = qids[: args.limit]

    acc = defaultdict(lambda: defaultdict(list))
    rows = {}
    with torch.no_grad():
        for qi, qid in enumerate(qids):
            q = feats[qid]
            hy = q["hyps"]
            X = torch.from_numpy(np.stack([h["feats"] for h in hy]))
            qf = torch.from_numpy(q["qfeats"])
            w, _, _ = model((X - mu) / sd, (qf - qmu) / qsd, X)
            m = include_mask(w, eps).numpy()
            wn = w.numpy() * m
            if wn.sum() <= 0:
                wn = w.numpy()
            wn = wn / wn.sum()

            gold = set(q["gold"])
            cands = {}
            for K in KS:
                if qid in sel and ("lhd", K) in sel[qid]:
                    cands[("lhd", K)] = sel[qid][("lhd", K)]
                if qid in sel and ("fixed", K) in sel[qid]:
                    cands[("fixed", K)] = sel[qid][("fixed", K)]
                if qid in ref and ("topk", K) in ref[qid]:
                    cands[("topk", K)] = ref[qid][("topk", K)]
                if qid in ref and ("ecd", K) in ref[qid]:
                    cands[("ecd", K)] = ref[qid][("ecd", K)]
                if qid in refv and ("vhd3", K) in refv[qid]:
                    cands[("vhd", K)] = refv[qid][("vhd3", K)]
            tt = list(q.get("test_type") or []) + ["ALL"]
            for (name, K), T in cands.items():
                F = F_of(T, hy, wn)
                pg, pa = P_of(T, hy, wn)
                gold_full = float(all(t in set(int(x) for x in T) for t in gold)) if gold else np.nan
                rec_ = None
                # evaluate() needs rec; compute recall directly instead
                hit = sum(1 for t in gold if t in set(int(x) for x in T))
                rec_ = hit / len(gold) if gold else np.nan
                rows.setdefault(qid, {})[f"{name}|{K}"] = dict(F=float(F), P_gold=float(pg), P_any=float(pa), gold_full=gold_full, recall=float(rec_))
                for t in tt:
                    a = acc[(name, K, t)]
                    a["F"].append(F); a["P_gold"].append(pg); a["P_any"].append(pa); a["gold_full"].append(gold_full)
                    a["gap"].append(F - pg); a["recall"].append(rec_)
            if qi % 400 == 0:
                print(qi, len(qids), flush=True)

    out = {"by_split": {}, "per_question": rows, "n": len(qids)}
    viol = 0
    for key, a in acc.items():
        name, K, t = key
        gap = np.array(a["gap"])
        viol += int((gap < -1e-9).sum())
        out["by_split"][f"{name}|{K}|{t}"] = dict(
            n=len(gap), F=float(np.mean(a["F"])), P_gold=float(np.mean(a["P_gold"])), P_any=float(np.mean(a["P_any"])),
            gold_full=float(np.nanmean(a["gold_full"])), recall=float(np.nanmean(a["recall"])),
            gap_mean=float(gap.mean()), gap_p50=float(np.percentile(gap, 50)), gap_p95=float(np.percentile(gap, 95)))
    out["proposition_violations"] = viol
    json.dump(out, open(args.out, "w"), indent=1)
    print("violations of F >= P:", viol)
    for K in KS:
        for t in ("ALL", "in_distribution", "unseen_relation_type", "unseen_graph_type"):
            line = f"K={K:3d} {t:20s} "
            for name in ("lhd", "fixed", "topk", "ecd", "vhd"):
                k = f"{name}|{K}|{t}"
                if k in out["by_split"]:
                    r = out["by_split"][k]
                    line += f"{name}: F={r['F']:.3f} P={r['P_gold']:.3f} gold={r['gold_full']:.3f} rec={r['recall']:.3f} | "
            print(line)


if __name__ == "__main__":
    main()
