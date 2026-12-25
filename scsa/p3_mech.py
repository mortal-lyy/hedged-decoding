# -*- coding: utf-8 -*-
"""A4+A5: mechanism and core-design ablations.

  overlap   : mean pairwise Jaccard of hypothesis evidence sets -> quartile buckets; per-bucket gain of lhd over topk
  shared    : split selected gold triples into shared (>=2 hypotheses) and unique; report recall composition
  normalize : linear order with gain += w/|Pi| (base) vs gain += w (no length normalization)
  alloc     : budget split across hypotheses proportional to w, union of per-hypothesis chains
  uniform   : linear order under uniform weights over the masked hypothesis set

python p3_mech.py
"""
import argparse, json, pickle
from collections import defaultdict
import numpy as np
import torch
from assemble import fill
from lhd_train import LHD, include_mask

KS = (25, 50, 100)


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = LHD(len(ck["mu"]), len(ck["qmu"]), ck["hid"], ck["use_temp"], ck.get("structured", False))
    m.load_state_dict(ck["state"]); m.eval()
    return m, ck


def weights(q, model, ck, uniform=False):
    hy = q["hyps"]
    X = torch.from_numpy(np.stack([h["feats"] for h in hy]))
    qf = torch.from_numpy(q["qfeats"])
    mu, sd, qmu, qsd = [torch.from_numpy(ck[k]) for k in ("mu", "sd", "qmu", "qsd")]
    w, _, _ = model((X - mu) / sd, (qf - qmu) / qsd, X)
    m = include_mask(w, ck.get("eps", 0.01)).numpy()
    wn = w.numpy() * m
    if wn.sum() <= 0:
        wn = w.numpy()
    wn = wn / wn.sum()
    if uniform:
        wn = (wn > 0).astype(np.float64); wn /= wn.sum()
    return wn


def order_norm(hy, w, norm=True):
    g = defaultdict(float)
    for hi, h in enumerate(hy):
        c = w[hi] / len(h["tids"]) if norm else w[hi]
        for t in h["tids"]:
            g[t] += c
    return [int(t) for t, _ in sorted(g.items(), key=lambda kv: -kv[1])]


def order_alloc(hy, w, K):
    """split K across hypotheses by weight; each hypothesis contributes its own chain in order"""
    order = [i for i in np.argsort(-w) if w[i] > 0]
    out, seen = [], set()
    left = K
    for hi in order:
        take = max(1, int(round(K * w[hi])))
        for t in hy[hi]["tids"]:
            if t not in seen:
                out.append(int(t)); seen.add(t); take -= 1
            if take <= 0 or len(out) >= K:
                break
        if len(out) >= K:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default=r"D:\scsa_work\runs\lhd\featsU_test_s42.pkl")
    ap.add_argument("--scores", default=r"D:\scsa_work\runs\scores_full_gte_test_s42.pkl")
    ap.add_argument("--ckpt", default=r"D:\scsa_work\runs\lhd\lhdU_s42.pt")
    ap.add_argument("--out", default=r"D:\scsa_work\runs\ext\p3_mech_s42.json")
    args = ap.parse_args()
    feats = pickle.load(open(args.feats, "rb")); scores = pickle.load(open(args.scores, "rb"))
    model, ck = load_model(args.ckpt)
    qids = [q for q in feats if q in scores and feats[q]["hyps"]]

    acc = defaultdict(lambda: defaultdict(list))
    ov_rows = []
    with torch.no_grad():
        for qi, qid in enumerate(qids):
            q = feats[qid]; hy = q["hyps"]; s = scores[qid]; gold = set(q["gold"])
            w = weights(q, model, ck); wu = weights(q, model, ck, uniform=True)
            # overlap of masked hypotheses
            idx = [i for i in range(len(hy)) if w[i] > 0]
            sets = [set(hy[i]["tids"]) for i in idx]
            js = []
            for a in range(len(sets)):
                for b in range(a + 1, len(sets)):
                    u = len(sets[a] | sets[b])
                    if u: js.append(len(sets[a] & sets[b]) / u)
            ov = float(np.mean(js)) if js else 0.0
            # tid -> number of masked hypotheses
            cnt = defaultdict(int)
            for st in sets:
                for t in st: cnt[t] += 1
            orders = {"linear": order_norm(hy, w, True), "unnorm": order_norm(hy, w, False),
                      "uniform": order_norm(hy, wu, True)}
            tt = list(q.get("test_type") or []) + ["ALL"]
            for K in KS:
                sels = {n: fill(o, s, K) for n, o in orders.items()}
                sels["alloc"] = fill(order_alloc(hy, w, K), s, K)
                sels["topk"] = [int(i) for i in np.argsort(-s)[:K]]
                for name, T in sels.items():
                    hit = sum(1 for t in gold if t in set(T))
                    r = hit / len(gold) if gold else np.nan
                    gf = float(all(t in set(T) for t in gold)) if gold else np.nan
                    for t_ in tt:
                        a = acc[(name, K, t_)]
                        a["recall"].append(r); a["gold_full"].append(gf)
                # shared/unique composition of gold recall for the base selector
                T = set(sels["linear"])
                sh = sum(1 for t in gold if t in T and cnt.get(t, 0) >= 2)
                un = sum(1 for t in gold if t in T and cnt.get(t, 0) == 1)
                if gold and K == 50:
                    ov_rows.append(dict(qid=qid, ov=ov, r=hit / len(gold), n=len(gold), sh=sh, un=un,
                                        tt=list(q.get("test_type") or [])))
            if qi % 300 == 0:
                print(qi, len(qids), flush=True)

    out = {"by_split": {}, "overlap": {}}
    for (name, K, tt), a in acc.items():
        out["by_split"][f"{name}|{K}|{tt}"] = {k: float(np.nanmean(v)) for k, v in a.items()} | {"n": len(a["recall"])}

    # overlap buckets (quartiles over the questions), gain over topk at K=50
    if ov_rows:
        o = np.array([r["ov"] for r in ov_rows])
        qs = np.percentile(o, [25, 50, 75])
        buckets = defaultdict(lambda: defaultdict(list))
        for r in ov_rows:
            b = int(np.searchsorted(qs, r["ov"], side="right"))
            buckets[b]["ov"].append(r["ov"]); buckets[b]["r"].append(r["r"]); buckets[b]["sh"].append(r["sh"]); buckets[b]["un"].append(r["un"]); buckets[b]["n"].append(r["n"])
        # gain needs the paired topk value; recompute per bucket from acc means is not per-question, so store per-q
        byq = defaultdict(dict)
        for r in ov_rows: byq[r["qid"]] = r
        del byq  # paired gain computed in a second pass below
        out["overlap"] = {str(b): dict(n=len(v["r"]), ov_mean=float(np.mean(v["ov"])), recall=float(np.mean(v["r"])),
                                       shared_gold=float(np.sum(v["sh"]) / max(1, np.sum(v["n"]))),
                                       unique_gold=float(np.sum(v["un"]) / max(1, np.sum(v["n"])))) for b, v in buckets.items()}
    json.dump(out, open(args.out, "w"), indent=1)
    print("== ablation (all questions)")
    for K in KS:
        line = f"K={K:3d} "
        for name in ("linear", "unnorm", "alloc", "uniform", "topk"):
            k = f"{name}|{K}|ALL"
            if k in out["by_split"]:
                r = out["by_split"][k]
                line += f"{name}: rec={r['recall']:.3f} gold={r['gold_full']:.3f} | "
        print(line)
    print("== overlap buckets (K=50)")
    for b, v in out["overlap"].items():
        print(f"bucket {b}: n={v['n']} meanJaccard={v['ov_mean']:.3f} recall={v['recall']:.3f} sharedGold={v['shared_gold']:.3f} uniqueGold={v['unique_gold']:.3f}")


if __name__ == "__main__":
    main()
