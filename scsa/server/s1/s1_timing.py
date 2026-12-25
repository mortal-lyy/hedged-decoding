# -*- coding: utf-8 -*-
"""S1 step 4: per-stage latency and memory on the expanded real-graph records.

Same four stages the paper reports (hypothesis construction / network forward / selection+fill, with
graph loading excluded), measured per question so the build ~ E^alpha fit can be compared with the
0.92 exponent obtained locally on tiled graphs.

python s1_timing.py --pkl s1_1e6.pkl --scores ... --rank ... --ckpt lhdL_s42.pt --tier 1000000 --out ...
"""
import argparse, gc, json, os, pickle, time
from collections import defaultdict
import numpy as np
import torch

import lhd_build
from lhd_train import LHD, include_mask

KS = (25, 50, 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--scores", required=True)
    ap.add_argument("--rank", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tier", type=int, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--m", type=int, default=20); ap.add_argument("--n-prior", type=int, default=5)
    args = ap.parse_args()

    try:
        import psutil
        proc = psutil.Process(); rss = lambda: proc.memory_info().rss / 1e6
    except Exception:
        rss = lambda: float("nan")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = LHD(len(ck["mu"]), len(ck["qmu"]), ck["hid"], ck["use_temp"], ck.get("structured", False)).to(device)
    model.load_state_dict(ck["state"]); model.eval()
    mu, sd, qmu, qsd = [torch.from_numpy(ck[k]).to(device) for k in ("mu", "sd", "qmu", "qsd")]
    eps = float(ck.get("eps", 0.0))

    recs = pickle.load(open(args.pkl, "rb"))
    scores = pickle.load(open(args.scores, "rb"))
    rank = pickle.load(open(args.rank, "rb"))
    recs_d = {r["id"]: r for r in recs}

    acc = defaultdict(list)
    with torch.no_grad():
        for r in recs:
            qid = r["id"]
            if qid not in scores or qid not in rank:
                continue
            s = np.asarray(scores[qid], dtype=np.float64)
            rk = np.asarray(rank[qid], dtype=np.float64)
            lhd_build._G["recs"] = {qid: r}
            lhd_build._G["scores"] = {qid: s}
            lhd_build._G["rank"] = {qid: rk}
            lhd_build._G["n_prior"] = args.n_prior
            gc.collect()
            m0 = rss()
            t0 = time.perf_counter()
            _, q = lhd_build.work((qid, args.m))
            t1 = time.perf_counter()
            if not q["hyps"]:
                continue
            X = torch.from_numpy(np.stack([h["feats"] for h in q["hyps"]])).to(device)
            qt = torch.from_numpy(np.asarray(q["qfeats"], dtype=np.float32)).to(device)
            w, _, _ = model((X - mu) / sd, (qt - qmu) / qsd, X)
            t2 = time.perf_counter()
            mk = include_mask(w, eps)
            g = defaultdict(float)
            for hi, h in enumerate(q["hyps"]):
                wn = float((w * mk)[hi])
                for tid in h["tids"]:
                    g[tid] += wn / max(1, len(h["tids"]))
            order = [int(x) for x, _ in sorted(g.items(), key=lambda kv: -kv[1])]
            gold = np.asarray(r["gold_mask"], dtype=bool)
            rec_recall = {}
            for K in KS:
                sel = order[:K]; seen = set(sel)
                if len(sel) < K:
                    for i in np.argsort(-s):
                        if len(sel) >= K:
                            break
                        if int(i) not in seen:
                            sel.append(int(i)); seen.add(int(i))
                ng = int(gold.sum())
                rec_recall[K] = (float(gold[sel].sum()) / ng) if ng else float("nan")
            t3 = time.perf_counter()
            m1 = rss()
            acc["E"].append(len(r["h"]))
            acc["build"].append((t1 - t0) * 1e3)
            acc["forward"].append((t2 - t1) * 1e3)
            acc["select"].append((t3 - t2) * 1e3)
            acc["rss"].append(m1 - m0)
            acc["hyps"].append(len(q["hyps"]))
            for K in KS:
                acc[f"recall{K}"].append(rec_recall[K])
            if len(acc["E"]) % 20 == 0:
                print(f"{len(acc['E'])} questions, last E={len(r['h'])} "
                      f"build={acc['build'][-1]:.0f} ms", flush=True)

    if not acc["E"]:
        raise SystemExit("no questions measured")
    res = dict(
        tier=args.tier, n=len(acc["E"]),
        edges_mean=float(np.mean(acc["E"])),
        build_ms=float(np.mean(acc["build"])), build_p95=float(np.percentile(acc["build"], 95)),
        forward_ms=float(np.mean(acc["forward"])), select_ms=float(np.mean(acc["select"])),
        rss_delta_mb=float(np.mean(acc["rss"])), hyps_q=float(np.mean(acc["hyps"])),
    )
    for K in KS:
        res[f"recall@{K}"] = float(np.nanmean(acc[f"recall{K}"]))
    total = res["build_ms"] + res["forward_ms"] + res["select_ms"]
    res["build_share"] = res["build_ms"] / total
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print(json.dumps(res, indent=1))
    print("saved", args.out)


if __name__ == "__main__":
    main()
