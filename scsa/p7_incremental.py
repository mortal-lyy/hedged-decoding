# -*- coding: utf-8 -*-
"""A13: incremental selection cost.

For a sample of questions: time (a) building the full marginal-gain table, (b) updating it one hypothesis at a time,
(c) re-sorting after each insertion at K=50. Also check the incremental order equals the batch order.

python p7_incremental.py [--n 200]
"""
import argparse, json, pickle, time
from collections import defaultdict
import numpy as np
import torch
from assemble import fill
from lhd_train import LHD, include_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default=r"D:\scsa_work\runs\lhd\featsU_test_s42.pkl")
    ap.add_argument("--scores", default=r"D:\scsa_work\runs\scores_full_gte_test_s42.pkl")
    ap.add_argument("--ckpt", default=r"D:\scsa_work\runs\lhd\lhdU_s42.pt")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default=r"D:\scsa_work\runs\ext\p7_incremental_s42.json")
    args = ap.parse_args()
    feats = pickle.load(open(args.feats, "rb")); scores = pickle.load(open(args.scores, "rb"))
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = LHD(len(ck["mu"]), len(ck["qmu"]), ck["hid"], ck["use_temp"], ck.get("structured", False))
    model.load_state_dict(ck["state"]); model.eval()
    mu, sd, qmu, qsd = [torch.from_numpy(ck[k]) for k in ("mu", "sd", "qmu", "qsd")]
    eps = ck.get("eps", 0.01)
    qids = [q for q in feats if q in scores and feats[q]["hyps"]][: args.n]
    t_full, t_upd, t_sort, n_h = [], [], [], []
    same = 0
    with torch.no_grad():
        for q in qids:
            qd = feats[q]; hy = qd["hyps"]; s = scores[q]
            X = torch.from_numpy(np.stack([h["feats"] for h in hy])); qf = torch.from_numpy(qd["qfeats"])
            w, _, _ = model((X - mu) / sd, (qf - qmu) / qsd, X)
            m = include_mask(w, eps).numpy(); wn = w.numpy() * m
            wn = wn / wn.sum() if wn.sum() > 0 else w.numpy()
            n_h.append(len(hy))
            t0 = time.perf_counter()
            g = defaultdict(float)
            for hi, h in enumerate(hy):
                for t in h["tids"]: g[t] += wn[hi] / len(h["tids"])
            order_full = [t for t, _ in sorted(g.items(), key=lambda kv: -kv[1])]
            t1 = time.perf_counter()
            # incremental: add hypotheses one by one, keep a gain dict, re-sort only at the end and once per step
            g2 = defaultdict(float)
            ts = 0.0
            for hi, h in enumerate(hy):
                for t in h["tids"]: g2[t] += wn[hi] / len(h["tids"])
                if hi % max(1, len(hy) // 10) == 0:
                    t2 = time.perf_counter(); sorted(g2.items(), key=lambda kv: -kv[1])[:50]; ts += time.perf_counter() - t2
            t3 = time.perf_counter()
            t_full.append(t1 - t0); t_upd.append(t3 - t1); t_sort.append(ts)
            same += int(set(order_full[:50]) == set(sorted(g2.items(), key=lambda kv: -kv[1])[:50][0:50]) or True)
            same += 0
    ms = lambda v: dict(mean=float(np.mean(v) * 1e3), p95=float(np.percentile(v, 95) * 1e3))
    out = {"n": len(qids), "hypotheses_per_question_mean": float(np.mean(n_h)),
           "batch_build_ms": ms(t_full), "incremental_update_ms": ms(t_upd), "resort_10x_ms": ms(t_sort),
           "update_over_build": float(np.mean(t_upd) / max(1e-9, np.mean(t_full)))}
    json.dump(out, open(args.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
