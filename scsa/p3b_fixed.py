# -*- coding: utf-8 -*-
"""A5b: ablation under FIXED path-cost weights (where hypothesis lengths actually differ), plus per-bucket gains.

fixed config per K: "kk|m|tau" (kk structures used or 'u3'; m candidates per structure; tau = path-cost softmax temperature)
w(z,a) = pz(z) * softmax(-cost(a|z)/tau). Variants: linear (normalized coverage), unnorm (no /|Pi|),
alloc (split K across hypotheses by weight), topk. Gains vs topk are paired per question and bucketed by overlap.

python p3b_fixed.py
"""
import argparse, json, pickle
from collections import defaultdict
import numpy as np
import torch
from assemble import fill
from lhd_train import LHD, include_mask

CFG = {25: ("u3", 10, 0.3), 50: ("u3", 20, 0.3), 100: ("6", 10, 0.3)}


def fixed_weights(hy, kk, m, tau, m_build=20):
    byz = defaultdict(list)
    for h in hy:
        f = h["feats"]
        ok = (f[2] > 0.5) if kk == "u3" else (h["z"] < int(kk))
        if ok and f[6] * m_build < m:
            byz[h["z"]].append(h)
    w = np.zeros(len(hy))
    pos = {id(h): i for i, h in enumerate(hy)}
    for z, hs in byz.items():
        c = np.array([h["feats"][3] for h in hs]); wa = np.exp(-(c - c.min()) / tau); wa /= wa.sum(); pz = float(np.exp(hs[0]["feats"][0]))
        for h, pa in zip(hs, wa):
            w[pos[id(h)]] = pz * pa
    return w


def order_norm(hy, w, norm=True):
    g = defaultdict(float)
    for hi, h in enumerate(hy):
        c = w[hi] / len(h["tids"]) if norm else w[hi]
        for t in h["tids"]:
            g[t] += c
    return [int(t) for t, _ in sorted(g.items(), key=lambda kv: -kv[1])]


def order_alloc(hy, w, K):
    out, seen = [], set()
    for hi in [i for i in np.argsort(-w) if w[i] > 0]:
        take = max(1, int(round(K * w[hi] / max(w.sum(), 1e-12))))
        for t in hy[hi]["tids"]:
            if t not in seen:
                out.append(int(t)); seen.add(t); take -= 1
            if take <= 0 or len(out) >= K: break
        if len(out) >= K: break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default=r"D:\scsa_work\runs\lhd\featsU_test_s42.pkl")
    ap.add_argument("--scores", default=r"D:\scsa_work\runs\scores_full_gte_test_s42.pkl")
    ap.add_argument("--ckpt", default=r"D:\scsa_work\runs\lhd\lhdU_s42.pt")
    ap.add_argument("--out", default=r"D:\scsa_work\runs\ext\p3b_fixed_s42.json")
    args = ap.parse_args()
    feats = pickle.load(open(args.feats, "rb")); scores = pickle.load(open(args.scores, "rb"))
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = LHD(len(ck["mu"]), len(ck["qmu"]), ck["hid"], ck["use_temp"], ck.get("structured", False))
    model.load_state_dict(ck["state"]); model.eval()
    mu, sd, qmu, qsd = [torch.from_numpy(ck[k]) for k in ("mu", "sd", "qmu", "qsd")]
    eps = ck.get("eps", 0.01)
    qids = [q for q in feats if q in scores and feats[q]["hyps"]]

    acc = defaultdict(lambda: defaultdict(list)); perq = {}
    with torch.no_grad():
        for qi, qid in enumerate(qids):
            q = feats[qid]; hy = q["hyps"]; s = scores[qid]; gold = set(q["gold"])
            X = torch.from_numpy(np.stack([h["feats"] for h in hy])); qf = torch.from_numpy(q["qfeats"])
            wl, _, _ = model((X - mu) / sd, (qf - qmu) / qsd, X)
            ml = include_mask(wl, eps).numpy(); wl = wl.numpy() * ml
            wl = wl / wl.sum() if wl.sum() > 0 else wl
            # overlap over masked learned hypotheses
            idx = [i for i in range(len(hy)) if wl[i] > 0]
            sets = [set(hy[i]["tids"]) for i in idx]
            js = [len(sets[a] & sets[b]) / max(1, len(sets[a] | sets[b])) for a in range(len(sets)) for b in range(a + 1, len(sets))]
            ov = float(np.mean(js)) if js else 0.0
            perq[qid] = {}
            for K in (25, 50, 100):
                kk, m, tau = CFG[K]
                wf = fixed_weights(hy, kk, m, tau)
                wf = wf / wf.sum() if wf.sum() > 0 else wf
                sels = {"lin": order_norm(hy, wf, True), "unn": order_norm(hy, wf, False), "alloc": order_alloc(hy, wf, K)}
                topk = [int(i) for i in np.argsort(-s)[:K]]
                roles = {}
                for name, o in sels.items():
                    T = fill(o, s, K); roles[name] = T
                roles["topk"] = topk
                roles["learntopk"] = fill(order_norm(hy, wl, True), s, K)
                for name, T in roles.items():
                    Ts = set(T); hit = sum(1 for t in gold if t in Ts)
                    r = hit / len(gold) if gold else np.nan
                    gf = float(all(t in Ts for t in gold)) if gold else np.nan
                    perq[qid][f"{name}|{K}"] = dict(r=r, g=gf, ov=ov)
                    for tt in list(q.get("test_type") or []) + ["ALL"]:
                        a = acc[(name, K, tt)]; a["recall"].append(r); a["gold_full"].append(gf)
            if qi % 300 == 0: print(qi, len(qids), flush=True)

    out = {"by_split": {}, "buckets": {}}
    for (name, K, tt), a in acc.items():
        out["by_split"][f"{name}|{K}|{tt}"] = {k: float(np.nanmean(v)) for k, v in a.items()} | {"n": len(a["recall"])}
    # buckets at K=50: paired gain vs topk
    for K in (25, 50, 100):
        rows = [(q, v) for q, v in perq.items() if f"lin|{K}" in v]
        ovs = np.array([v[f"lin|{K}"]["ov"] for _, v in rows]); qs = np.percentile(ovs, [25, 50, 75])
        buckets = defaultdict(lambda: defaultdict(list))
        for q, v in rows:
            b = int(np.searchsorted(qs, v[f"lin|{K}"]["ov"], side="right"))
            base = v[f"topk|{K}"]["r"]
            for name in ("lin", "unn", "alloc", "learntopk"):
                buckets[b][name].append(v[f"{name}|{K}"]["r"])
            buckets[b]["gain_lin"].append(v[f"lin|{K}"]["r"] - base)
            buckets[b]["gain_unn"].append(v[f"unn|{K}"]["r"] - base)
            buckets[b]["gain_alloc"].append(v[f"alloc|{K}"]["r"] - base)
            buckets[b]["gain_learn"].append(v[f"learntopk|{K}"]["r"] - base)
        out["buckets"][str(K)] = {str(b): dict(n=len(v["gain_lin"]), gain_lin=float(np.mean(v["gain_lin"])), gain_unn=float(np.mean(v["gain_unn"])),
                                               gain_alloc=float(np.mean(v["gain_alloc"])), gain_learn=float(np.mean(v["gain_learn"])),
                                               rec_lin=float(np.mean(v["lin"])), rec_unn=float(np.mean(v["unn"])), rec_alloc=float(np.mean(v["alloc"])))
                                   for b, v in sorted(buckets.items())}
    json.dump(out, open(args.out, "w"), indent=1)
    print("== fixed-weight ablation")
    for K in (25, 50, 100):
        line = f"K={K:3d} "
        for name in ("lin", "unn", "alloc", "learntopk", "topk"):
            k = f"{name}|{K}|ALL"
            if k in out["by_split"]:
                r = out["by_split"][k]; line += f"{name}: rec={r['recall']:.3f} gold={r['gold_full']:.3f} | "
        print(line)
    print("== bucket gains vs topk")
    for K, d in out["buckets"].items():
        print(f"K={K}: " + " ".join(f"b{b} n={v['n']} lin={v['gain_lin']:+.3f} unn={v['gain_unn']:+.3f} alloc={v['gain_alloc']:+.3f} learn={v['gain_learn']:+.3f}" for b, v in d.items()))


if __name__ == "__main__":
    main()
