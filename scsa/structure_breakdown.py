"""Item 9 analysis: per-structure breakdown of final_eval selections (several runs side by side) + paired bootstrap
between runs for the same strategy. Structure classes come from the gold sketch (seed depth vector).

python structure_breakdown.py --pkl test.pkl --sels base=final2_s42_sel.pkl ctrl=final_ctrl_s42_sel.pkl hn=final_hn_s42_sel.pkl --ks 50 100
"""
import argparse, pickle
from collections import defaultdict
import numpy as np
from assemble import evaluate


def struct_class(rec):
    d = [x for x in rec["sketch"]["seed_depths"] if x > 0]
    ns = len(rec["seed_ids"]); md = max(d) if d else 0
    if ns == 1:
        return "1seed_chain_d%d" % min(md, 3) if md >= 2 else "1seed_d1"
    if ns == 2:
        return "2seed_maxd%d" % min(md, 2)
    return "3+seed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--sels", nargs="+", required=True); ap.add_argument("--ks", nargs="+", type=int, default=[50, 100])
    ap.add_argument("--strategies", nargs="+", default=["topk", "star", "ecd", "hhr"])
    args = ap.parse_args()
    recs = {r["id"]: r for r in pickle.load(open(args.pkl, "rb"))}
    runs = {}
    for spec in args.sels:
        name, path = spec.split("=", 1); runs[name] = pickle.load(open(path, "rb"))
    names = list(runs)
    common = set.intersection(*[set(v.keys()) for v in runs.values()])
    per = {n: defaultdict(dict) for n in names}  # run -> qid -> (strat,K) -> recall
    cls = {}
    for qid in common:
        rec = recs[qid]
        if rec["gold_mask"].sum() == 0:
            continue
        cls[qid] = struct_class(rec)
        for n in names:
            for (st, K), sel in runs[n][qid].items():
                if st in args.strategies and K in args.ks:
                    per[n][qid][(st, K)] = evaluate(rec, sel, K)["recall"]
    classes = sorted(set(cls.values())); rng = np.random.default_rng(0)
    for K in args.ks:
        print(f"\n===== K={K} : mean gold-triple recall per structure class (rows) x run/strategy (cols) =====")
        hdr = f"{'class':16s} {'n':>5s} " + " ".join(f"{n}:{st}"[:14].rjust(14) for n in names for st in args.strategies)
        print(hdr)
        for c in classes + ["ALL"]:
            ids = [q for q in cls if (c == "ALL" or cls[q] == c) and all((st, K) in per[n][q] for n in names for st in args.strategies)]
            if not ids:
                continue
            row = " ".join(f"{np.mean([per[n][q][(st, K)] for q in ids]):14.3f}" for n in names for st in args.strategies)
            print(f"{c:16s} {len(ids):5d} {row}")
        if len(names) >= 2:
            base = names[0]
            for other in names[1:]:
                for st in args.strategies:
                    for c in classes + ["ALL"]:
                        ids = [q for q in cls if (c == "ALL" or cls[q] == c) and (st, K) in per[base][q] and (st, K) in per[other][q]]
                        if len(ids) < 20:
                            continue
                        d = np.array([per[other][q][(st, K)] - per[base][q][(st, K)] for q in ids])
                        b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
                        sig = "*" if (np.percentile(b, 2.5) > 0 or np.percentile(b, 97.5) < 0) else " "
                        print(f"  {other}-{base} {st:5s} K={K:3d} {c:16s} n={len(ids):5d} {d.mean():+.4f} [{np.percentile(b, 2.5):+.4f},{np.percentile(b, 97.5):+.4f}]{sig}")


if __name__ == "__main__":
    main()
