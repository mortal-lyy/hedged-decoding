# -*- coding: utf-8 -*-
"""V3.2: anytime curve and marginal efficiency, derived from p4 sweep outputs.

Reads p4_*_{variant}_s{seed}.json files and prints, for lhd and topk, recall at each budget plus the marginal recall
per additional selected triple between adjacent budgets; writes a combined JSON.

python z3_anytime.py --files D:\scsa_work\runs\ext\p4_lhdU_s42.json ...
"""
import argparse, json, glob, os
import numpy as np


def curve(bud):
    ks = sorted({int(k.split("|")[1]) for k in bud})
    out = {}
    for st in ("lhd", "topk"):
        rec = [bud.get(f"{st}|{k}", {}).get("r", float("nan")) for k in ks]
        marg = [float("nan")] + [(rec[i] - rec[i - 1]) / (ks[i] - ks[i - 1]) for i in range(1, len(ks))]
        out[st] = dict(K=ks, recall=[float(x) for x in rec], marginal=[float(x) for x in marg])
    # crossover: first budget where topk marginal exceeds lhd marginal
    cross = None
    for i in range(1, len(ks)):
        if out["topk"]["marginal"][i] > out["lhd"]["marginal"][i]:
            cross = ks[i]; break
    out["cross_topk_overtakes_at"] = cross
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--out", default=r"D:\scsa_work\runs\ext\z3_anytime.json")
    args = ap.parse_args()
    res = {}
    for f in args.files:
        d = json.load(open(f))
        if "budget" not in d: continue
        c = curve(d["budget"])
        tag = os.path.basename(f).replace(".json", "")
        res[tag] = c
        print(f"== {tag}  (topk overtakes marginal at K={c['cross_topk_overtakes_at']})")
        for st in ("lhd", "topk"):
            print(f"  {st:4s} " + " ".join(f"K={k}:{r:.3f}({m:+.4f})" for k, r, m in zip(c[st]["K"], c[st]["recall"], c[st]["marginal"]) if not np.isnan(r)))
    json.dump(res, open(args.out, "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
