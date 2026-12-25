"""E4: label-free structural-diversity statistic vs hedging gain, across datasets.
Statistic per question (computable from the candidate graph + scorer only, no labels):
  n_seeds            : number of topic entities
  ambiguity A        : number of distinct top-1 candidate answers across the top-5 prior structure hypotheses
Gain = recall@K(hedged) - recall@K(topk), bucketed by n_seeds and A.

python e4_diversity.py --k 50 --sets GTSQA=test.pkl:scores.pkl:sel.pkl:star CWQ=... WebQSP=...
"""
import argparse, json, pickle
from collections import defaultdict
import numpy as np
from assemble import steiner_star, top_joint_sketches, evaluate

PRIOR = [0.74, 0.22, 0.035, 0.004, 0.001]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=50); ap.add_argument("--sets", nargs="+", required=True); ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = {}; pooled = []
    for spec in args.sets:
        name, rest = spec.split("=", 1); pkl, scp, selp, hedged = rest.split(";")
        recs = pickle.load(open(pkl, "rb")); scores = pickle.load(open(scp, "rb")); sels = pickle.load(open(selp, "rb"))
        rows = []
        for rec in recs:
            s = scores.get(rec["id"]); d = sels.get(rec["id"])
            if s is None or len(s) == 0 or rec["gold_mask"].sum() == 0 or not rec["seed_ids"] or not d or (hedged, args.k) not in d or ("topk", args.k) not in d:
                continue
            h, t, n, seeds = rec["h"], rec["t"], len(rec["ent_labels"]), rec["seed_ids"]
            combos = top_joint_sketches(np.array([PRIOR] * len(seeds)), 5); tops = set()
            for depths, _ in combos:
                _, cands = steiner_star(h, t, s, seeds, depths, n, 1, return_cands=True)
                if cands:
                    tops.add(cands[0])
            A = max(1, len(tops)); ns = len(seeds)
            g = evaluate(rec, d[(hedged, args.k)], args.k)["recall"] - evaluate(rec, d[("topk", args.k)], args.k)["recall"]
            rows.append((ns, A, g)); pooled.append((name, ns, A, g))
        rows = np.array(rows, dtype=float)
        print(f"\n== {name}: n={len(rows)}, mean gain {rows[:,2].mean():+.3f}; seeds dist " + ", ".join(f"{int(v)}:{(rows[:,0]==v).mean():.2f}" for v in sorted(set(rows[:,0]))) + f"; share A>=2 {(rows[:,1]>=2).mean():.2f}")
        for lab, col, buckets in (("n_seeds", 0, [(1, 1), (2, 2), (3, 99)]), ("ambiguity A", 1, [(1, 1), (2, 2), (3, 99)])):
            cells = []
            for lo, hi in buckets:
                m = (rows[:, col] >= lo) & (rows[:, col] <= hi)
                if m.sum():
                    cells.append(f"{lo if lo==hi else str(lo)+'+'}: {rows[m,2].mean():+.3f} (n={int(m.sum())})")
                    out[f"{name}|{lab}|{lo}"] = dict(gain=float(rows[m, 2].mean()), n=int(m.sum()))
            print(f"  gain by {lab}: " + " | ".join(cells))
        # joint
        cells = []
        for ns in (1, 2):
            for A_lo, A_hi in ((1, 1), (2, 99)):
                m = (rows[:, 0] == ns) & (rows[:, 1] >= A_lo) & (rows[:, 1] <= A_hi)
                if m.sum() >= 20:
                    cells.append(f"seeds={ns},A{'=1' if A_hi==1 else '>=2'}: {rows[m,2].mean():+.3f} (n={int(m.sum())})")
        m = rows[:, 0] >= 3
        if m.sum() >= 20:
            cells.append(f"seeds>=3: {rows[m,2].mean():+.3f} (n={int(m.sum())})")
        print("  joint: " + " | ".join(cells))
    P = np.array([(ns, A, g) for _, ns, A, g in pooled], dtype=float)
    print(f"\npooled Spearman-like rank corr (gain vs n_seeds) {np.corrcoef(np.argsort(np.argsort(P[:,0])), np.argsort(np.argsort(P[:,2])))[0,1]:.3f}; (gain vs A) {np.corrcoef(np.argsort(np.argsort(P[:,1])), np.argsort(np.argsort(P[:,2])))[0,1]:.3f}")
    json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
