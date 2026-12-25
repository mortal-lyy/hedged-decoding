# -*- coding: utf-8 -*-
"""V3.1: latency decomposition.

Per question: (A) hypothesis construction: structure search + candidate chains (bounded Dijkstra), (B) feature
assembly + weight-network forward, (C) selection: gain table + sort + top-K fill. Reports mean / p50 / p95 per stage,
their shares, and construction time by graph size.

python p11_latency.py --pkl D:\scsa_work\data\proc\test_sub400.pkl --scores ... --ckpt ... [--rank-scores ...]
"""
import argparse, json, pickle, time
from collections import defaultdict
import numpy as np
import torch

import lhd_build
from lhd_train import LHD, include_mask

KS = (25, 50, 100)


def ms(v):
    v = np.asarray(v) * 1e3
    return dict(mean=float(v.mean()), p50=float(np.median(v)), p95=float(np.percentile(v, 95)), n=int(len(v)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--rank-scores", default=None)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--m", type=int, default=20)
    ap.add_argument("--out", default=r"D:\scsa_work\runs\ext\p11_latency.json")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recs = pickle.load(open(args.pkl, "rb")); scores = pickle.load(open(args.scores, "rb"))
    recs_d = {r["id"]: r for r in recs}
    lhd_build.init(args.pkl, args.scores, args.rank_scores)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = LHD(len(ck["mu"]), len(ck["qmu"]), ck["hid"], ck["use_temp"], ck.get("structured", False)).to(device)
    model.load_state_dict(ck["state"]); model.eval()
    mu, sd, qmu, qsd = [torch.from_numpy(ck[k]).to(device) for k in ("mu", "sd", "qmu", "qsd")]
    eps = float(ck.get("eps", 0.0))
    qids = [r["id"] for r in recs if r.get("gold_mask") is not None and r["gold_mask"].sum() > 0 and r.get("seed_ids") and r["id"] in scores][: args.n]
    print(f"questions={len(qids)} ckpt dims=({len(ck['mu'])},{len(ck['qmu'])})", flush=True)
    tA, tB, tC, edges = [], [], [], []
    with torch.no_grad():
        for qi, qid in enumerate(qids):
            r = recs_d[qid]; s = np.asarray(scores[qid])
            t0 = time.perf_counter()
            _, q = lhd_build.work((qid, args.m))
            t1 = time.perf_counter()
            if not q["hyps"]:
                continue
            X = torch.from_numpy(np.stack([h["feats"] for h in q["hyps"]])).to(device)
            qt = torch.from_numpy(np.asarray(q["qfeats"], dtype=np.float32)).to(device)
            w, _, _ = model((X - mu) / sd, (qt - qmu) / qsd, X)
            m = include_mask(w, eps)
            tid_index = {}
            for h in q["hyps"]:
                for t in h["tids"]: tid_index.setdefault(t, len(tid_index))
            U = sorted(tid_index, key=tid_index.get)
            t2 = time.perf_counter()
            g = defaultdict(float)
            for hi, h in enumerate(q["hyps"]):
                wn = float((w * m)[hi])
                for t in h["tids"]: g[t] += wn / max(1, len(h["tids"]))
            order = [int(t) for t, _ in sorted(g.items(), key=lambda kv: -kv[1])]
            for K in KS:
                sel = order[:K]; seen = set(sel)
                if len(sel) < K:
                    for i in np.argsort(-s):
                        if len(sel) >= K: break
                        if int(i) not in seen: sel.append(int(i)); seen.add(int(i))
            t3 = time.perf_counter()
            tA.append(t1 - t0); tB.append(t2 - t1); tC.append(t3 - t2); edges.append(len(r["h"]))
            if qi % 50 == 0: print(qi, len(qids), flush=True)
    A, B, C = ms(tA), ms(tB), ms(tC)
    tot = A["mean"] + B["mean"] + C["mean"]
    by_size = {}
    edges = np.asarray(edges); a = np.asarray(tA) * 1e3
    if len(edges):
        qs = np.percentile(edges, [0, 25, 50, 75, 100])
        for i in range(4):
            lo, hi = qs[i], qs[i + 1]
            sel = (edges >= lo) & (edges <= hi if i == 3 else edges < hi)
            if sel.sum(): by_size[f"q{i+1}"] = dict(edges=(float(lo), float(hi)), n=int(sel.sum()), build_mean=float(a[sel].mean()))
    out = dict(n=len(tA), build_ms=A, forward_ms=B, select_ms=C,
               shares=dict(build=A["mean"] / tot, forward=B["mean"] / tot, select=C["mean"] / tot),
               build_by_graph_size=by_size,
               raw=dict(edges=[int(x) for x in edges], build_ms=[float(x) for x in np.asarray(tA) * 1e3],
                        forward_ms=[float(x) for x in np.asarray(tB) * 1e3], select_ms=[float(x) for x in np.asarray(tC) * 1e3]),
               hypotheses_per_question=float(np.mean([len(q["hyps"]) for q in [lhd_build.work((qid, args.m))[1] for qid in qids[:20]]])) if qids else None)
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"build mean/p50/p95 = {A['mean']:.1f}/{A['p50']:.1f}/{A['p95']:.1f} ms  share={out['shares']['build']:.2%}")
    print(f"forward               = {B['mean']:.2f}/{B['p50']:.2f}/{B['p95']:.2f} ms  share={out['shares']['forward']:.2%}")
    print(f"select+fill           = {C['mean']:.2f}/{C['p50']:.2f}/{C['p95']:.2f} ms  share={out['shares']['select']:.2%}")
    print("by graph size:", json.dumps(by_size))
    print("saved", args.out)


if __name__ == "__main__":
    main()
