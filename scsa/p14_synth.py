# -*- coding: utf-8 -*-
"""S4: real local scale stress test.

Takes GTSQA questions and expands each candidate graph to 1e5 / 5e5 / 1e6 edges by tiling distractor
edges (gold mask kept on the first copy), then measures hypothesis construction, network forward and
selection time plus RSS memory. This measures the implementation, not recall (selection is not meaningful
on duplicated evidence).

python p14_synth.py [--n 15] [--targets 100000 500000 1000000]
"""
import argparse, json, os, pickle, time
from collections import defaultdict
import numpy as np
import torch

import lhd_build
from lhd_train import LHD, include_mask

ROOT = r"D:\scsa_work\runs"
L = os.path.join(ROOT, "lhd")
P = r"D:\scsa_work\data\proc\test.pkl"
SCORES = os.path.join(ROOT, "scores_full_gte_test_s42.pkl")
RANK = os.path.join(ROOT, "rank", "rank_test_s42.pkl")
CKPT = os.path.join(L, "lhdL_s42.pt")
KS = (25, 50, 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--targets", nargs="+", type=int, default=[100000, 500000, 1000000])
    ap.add_argument("--m", type=int, default=20)
    ap.add_argument("--out", default=os.path.join(ROOT, "ext", "p14_synth.json"))
    args = ap.parse_args()
    try:
        import psutil
        proc = psutil.Process()
        rss = lambda: proc.memory_info().rss / 1e6
    except Exception:
        rss = lambda: float("nan")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = LHD(len(ck["mu"]), len(ck["qmu"]), ck["hid"], ck["use_temp"], ck.get("structured", False)).to(device)
    model.load_state_dict(ck["state"]); model.eval()
    mu, sd, qmu, qsd = [torch.from_numpy(ck[k]).to(device) for k in ("mu", "sd", "qmu", "qsd")]
    eps = float(ck.get("eps", 0.0))
    recs = pickle.load(open(P, "rb")); scores = pickle.load(open(SCORES, "rb"))
    rank = pickle.load(open(RANK, "rb"))
    qids = [r["id"] for r in recs if r.get("gold_mask") is not None and r["gold_mask"].sum() > 0
            and r.get("seed_ids") and r["id"] in scores and r["id"] in rank][: args.n]
    recs_d = {r["id"]: r for r in recs}
    out = {str(T): {"build": [], "forward": [], "select": [], "rss_delta": [], "hyps": []} for T in args.targets}
    with torch.no_grad():
        for qid in qids:
            r0 = recs_d[qid]; s0 = np.asarray(scores[qid], dtype=np.float64)
            E0 = len(r0["h"])
            for T in args.targets:
                rep = int(np.ceil(T / E0))
                h = np.tile(np.asarray(r0["h"]), rep)[:T]
                t = np.tile(np.asarray(r0["t"]), rep)[:T]
                rr = np.tile(np.asarray(r0["r"]), rep)[:T]
                gm = np.zeros(T, dtype=bool)
                gm[:len(r0["gold_mask"])] = np.asarray(r0["gold_mask"], dtype=bool)
                s_new = np.tile(s0, rep)[:T]
                r0r = np.asarray(rank[qid], dtype=np.float64)
                r_new = np.tile(r0r, rep)[:T]
                rec2 = dict(r0); rec2.update(h=h, t=t, r=rr, gold_mask=gm)
                lhd_build._G["recs"] = {qid: rec2}
                lhd_build._G["scores"] = {qid: s_new}
                lhd_build._G["rank"] = {qid: r_new}
                lhd_build._G["n_prior"] = 5
                # force potential GC before the measurement
                import gc; gc.collect()
                m0 = rss()
                t0 = time.perf_counter()
                _, q = lhd_build.work((qid, args.m))
                t1 = time.perf_counter()
                if not q["hyps"]:
                    continue
                X = torch.from_numpy(np.stack([h_["feats"] for h_ in q["hyps"]])).to(device)
                qt = torch.from_numpy(np.asarray(q["qfeats"], dtype=np.float32)).to(device)
                w, _, _ = model((X - mu) / sd, (qt - qmu) / qsd, X)
                t2 = time.perf_counter()
                m = include_mask(w, eps)
                g = defaultdict(float)
                for hi, h_ in enumerate(q["hyps"]):
                    wn = float((w * m)[hi])
                    for tid in h_["tids"]: g[tid] += wn / max(1, len(h_["tids"]))
                order = [int(x) for x, _ in sorted(g.items(), key=lambda kv: -kv[1])]
                for K in KS:
                    sel = order[:K]; seen = set(sel)
                    if len(sel) < K:
                        for i in np.argsort(-s_new):
                            if len(sel) >= K: break
                            if int(i) not in seen: sel.append(int(i)); seen.add(int(i))
                t3 = time.perf_counter()
                m1 = rss()
                o = out[str(T)]
                o["build"].append((t1 - t0) * 1e3); o["forward"].append((t2 - t1) * 1e3)
                o["select"].append((t3 - t2) * 1e3); o["rss_delta"].append(m1 - m0); o["hyps"].append(len(q["hyps"]))
            print(f"qid {qid} E0={E0} done", flush=True)
    res = {}
    for T, o in out.items():
        if not o["build"]:
            res[T] = None; continue
        res[T] = dict(n=len(o["build"]),
                      build_ms=float(np.mean(o["build"])), build_p95=float(np.percentile(o["build"], 95)),
                      forward_ms=float(np.mean(o["forward"])), select_ms=float(np.mean(o["select"])),
                      rss_delta_mb=float(np.mean(o["rss_delta"])), hyps_q=float(np.mean(o["hyps"])))
        print(f"E={int(T):>7d} n={res[T]['n']} build={res[T]['build_ms']:.0f} ms p95={res[T]['build_p95']:.0f} "
              f"forward={res[T]['forward_ms']:.1f} ms select={res[T]['select_ms']:.1f} ms "
              f"rss+={res[T]['rss_delta_mb']:.0f} MB hyps/q={res[T]['hyps_q']:.0f}", flush=True)
    json.dump(dict(n_questions=len(qids), res=res), open(args.out, "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
