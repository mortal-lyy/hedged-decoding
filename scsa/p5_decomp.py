# -*- coding: utf-8 -*-
"""A8: error decomposition at the question level.

  upper       = min(1, K/|E_ref|)                      perfect selection given the reference evidence
  oracle-answer = best gold-answer hypothesis in the hypothesis set (max weight), chain filled to K
  current     = lhd selection
  answer error     = upper - oracle-answer   (the reference evidence that the hypothesis set cannot express)
  allocation error = oracle-answer - current (what weighting/budget allocation loses inside the set)
Also: candidate hit rate (a gold-answer hypothesis exists in the set).

python p5_decomp.py
"""
import argparse, json, pickle
from collections import defaultdict
import numpy as np
import torch
from assemble import fill
from lhd_train import LHD, include_mask

KS = (25, 50, 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default=r"D:\scsa_work\runs\lhd\featsU_test_s42.pkl")
    ap.add_argument("--scores", default=r"D:\scsa_work\runs\scores_full_gte_test_s42.pkl")
    ap.add_argument("--ckpt", default=r"D:\scsa_work\runs\lhd\lhdU_s42.pt")
    ap.add_argument("--out", default=r"D:\scsa_work\runs\ext\p5_decomp_s42.json")
    ap.add_argument("--dump-perq", default=None, help="optional JSON: per-question upper/current/oracle/answerInHyp")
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
            q = feats[qid]; hy = q["hyps"]; s = scores[qid]; gold = set(q["gold"]); ng = max(1, len(gold))
            X = torch.from_numpy(np.stack([h["feats"] for h in hy])); qf = torch.from_numpy(q["qfeats"])
            w, _, _ = model((X - mu) / sd, (qf - qmu) / qsd, X)
            m = include_mask(w, eps).numpy(); wn = w.numpy() * m
            wn = wn / wn.sum() if wn.sum() > 0 else w.numpy()
            g = defaultdict(float)
            for hi, h in enumerate(hy):
                for t in h["tids"]: g[t] += wn[hi] / len(h["tids"])
            order = [int(t) for t, _ in sorted(g.items(), key=lambda kv: -kv[1])]
            lab = [i for i, h in enumerate(hy) if h["label"] == 1]
            best_lab = max(lab, key=lambda i: wn[i]) if lab else None
            orc = fill(hy[best_lab]["tids"], s, max(KS)) if best_lab is not None else []
            tt = list(q.get("test_type") or []) + ["ALL"]
            for K in KS:
                up = min(1.0, K / ng)
                cur = fill(order, s, K); curs = set(cur); cur_hit = sum(1 for t in gold if t in curs)
                ors = set(orc[:K]) if orc else set(); or_hit = sum(1 for t in gold if t in ors)
                a = acc[K]
                a["upper"].append(up); a["cur"].append(cur_hit / ng); a["orc"].append(or_hit / ng)
                a["ans_hit"].append(float(best_lab is not None))
                a["ans_err"].append(up - or_hit / ng); a["alloc_err"].append(or_hit / ng - cur_hit / ng)
                a["tot_err"].append(up - cur_hit / ng)
                for t_ in tt: acc[(K, t_)]["cur"].append(cur_hit / ng)
            perq[qid] = {"K50": {"cur": acc[50]["cur"][-1], "orc": acc[50]["orc"][-1], "up": acc[50]["upper"][-1],
                                "ans_hit": acc[50]["ans_hit"][-1]}, "n_gold": ng, "test_type": list(q.get("test_type") or [])}
            if qi % 400 == 0: print(qi, len(qids), flush=True)

    out = {}
    for k, a in acc.items():
        if isinstance(k, int):
            out[str(k)] = {m: float(np.mean(v)) for m, v in a.items()} | {"n": len(a["cur"])}
    json.dump(out, open(args.out, "w"), indent=1)
    if args.dump_perq:
        json.dump(perq, open(args.dump_perq, "w"))
        print("per-question dump ->", args.dump_perq)
    for K in KS:
        r = out[str(K)]
        print(f"K={K:3d}: upper={r['upper']:.3f} oracleAnswer={r['orc']:.3f} current={r['cur']:.3f} | "
              f"answerErr={r['ans_err']:.3f} allocErr={r['alloc_err']:.3f} totalErr={r['tot_err']:.3f} | "
              f"answerInHyp={r['ans_hit']:.3f} | share_answerErr={r['ans_err']/max(1e-9,r['tot_err']):.1%}")


if __name__ == "__main__":
    main()
