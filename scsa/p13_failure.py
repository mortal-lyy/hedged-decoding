# -*- coding: utf-8 -*-
"""V3.4: failure taxonomy at K=50.

Per question classify the worst-stage failure:
  A success_full_gold_reader_ok     selection covers all gold and the reader is right (or no reader attached)
  B reader_error_full_gold           selection covers all gold, reader wrong
  C allocation                       gold available in the hypothesis set, selection missed it (oracle>current)
  D coverage_partial                 only part of gold is reachable in the hypothesis set
  E coverage_none                    no gold triple inside the hypothesis set (candidate-graph/hypothesis failure)

python p13_failure.py --feats ... --scores ... --ckpt ... [--reader D:\...\readerD_lhdU_50_s42.json]
"""
import argparse, json, pickle
from collections import Counter, defaultdict
import numpy as np
import torch

from assemble import fill
from lhd_train import LHD, include_mask

K = 50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--reader", default=None)
    ap.add_argument("--out", default=r"D:\scsa_work\runs\ext\p13_failure.json")
    args = ap.parse_args()
    feats = pickle.load(open(args.feats, "rb")); scores = pickle.load(open(args.scores, "rb"))
    reader = json.load(open(args.reader)) if args.reader else {}
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = LHD(len(ck["mu"]), len(ck["qmu"]), ck["hid"], ck["use_temp"], ck.get("structured", False))
    model.load_state_dict(ck["state"]); model.eval()
    mu, sd, qmu, qsd = [torch.from_numpy(ck[k]) for k in ("mu", "sd", "qmu", "qsd")]
    eps = float(ck.get("eps", 0.0))
    drop = list(ck.get("drop_feats", []) or [])
    cats = Counter(); by_cat = defaultdict(lambda: defaultdict(list)); perq = {}
    with torch.no_grad():
        for qid, q in feats.items():
            if qid not in scores or not q["hyps"]: continue
            gold = set(int(t) for t in q["gold"]); ng = len(gold)
            if ng == 0: continue
            X = torch.from_numpy(np.stack([h["feats"] for h in q["hyps"]]))
            if drop: X[:, drop] = 0.0
            qf = torch.from_numpy(np.asarray(q["qfeats"], dtype=np.float32))
            w, _, _ = model((X - mu) / sd, (qf - qmu) / qsd, X)
            m = include_mask(w, eps); wn = (w * m).numpy()
            wn = wn / wn.sum() if wn.sum() > 0 else w.numpy()
            g = defaultdict(float)
            for hi, h in enumerate(q["hyps"]):
                for t in h["tids"]: g[t] += wn[hi] / len(h["tids"])
            order = [int(t) for t, _ in sorted(g.items(), key=lambda kv: -kv[1])]
            cur = set(fill(order, scores[qid], K))
            lab = [i for i, h in enumerate(q["hyps"]) if h["label"] == 1]
            best = max(lab, key=lambda i: wn[i]) if lab else None
            orc = set(fill(q["hyps"][best]["tids"], scores[qid], K)) if best is not None else set()
            c_rec = len(cur & gold) / ng
            o_rec = len(orc & gold) / ng
            em = None
            if str(qid) in reader and isinstance(reader[str(qid)], dict):
                em = bool(reader[str(qid)].get("em"))
            if em is None:
                cat = "A_sel_full" if c_rec >= 1.0 else ("C_allocation" if o_rec > c_rec else ("D_coverage_partial" if o_rec > 0 else "E_coverage_none"))
            elif c_rec >= 1.0 and em:
                cat = "A_success"
            elif c_rec >= 1.0 and not em:
                cat = "B_reader_error"
            elif o_rec > c_rec:
                cat = "C_allocation"
            elif o_rec > 0:
                cat = "D_coverage_partial"
            else:
                cat = "E_coverage_none"
            cats[cat] += 1
            by_cat[cat]["c_rec"].append(c_rec); by_cat[cat]["o_rec"].append(o_rec); by_cat[cat]["n_gold"].append(ng)
            perq[str(qid)] = dict(cat=cat, c_rec=c_rec, o_rec=o_rec, em=em, n_gold=ng)
    n = sum(cats.values())
    out = dict(n=n, counts=dict(cats), shares={k: v / n for k, v in cats.items()},
               by_cat={k: {m: float(np.mean(v)) for m, v in d.items()} | {"n": cats[k]} for k, d in by_cat.items()},
               perq=perq)
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"n={n}")
    for k in sorted(cats): print(f"  {k:22s} {cats[k]:5d}  {cats[k]/n:6.1%}  meanC={np.mean(by_cat[k]['c_rec']):.3f} meanO={np.mean(by_cat[k]['o_rec']):.3f}")
    print("saved", args.out)


if __name__ == "__main__":
    main()
