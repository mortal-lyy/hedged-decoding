"""Paired bootstrap significance for retrieval metrics between strategies, per test_type.
python significance.py --pkl test.pkl --sel sel_gold_s42.pkl --k 100 --pairs scsa:topk scsa:star scsa_oracle:scsa
"""
import argparse, pickle
import numpy as np
from assemble import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--sel", required=True)
    ap.add_argument("--k", type=int, default=100); ap.add_argument("--pairs", nargs="+", default=["scsa:topk", "scsa:star", "scsa_oracle:scsa", "star:topk"])
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    recs = {r["id"]: r for r in pickle.load(open(args.pkl, "rb"))}
    sels = pickle.load(open(args.sel, "rb"))
    rng = np.random.default_rng(0)
    for pair in args.pairs:
        a, b = pair.split(":")
        for tt in ["ALL", "in_distribution", "unseen_relation_type", "unseen_graph_type"]:
            rows = []
            for qid, d in sels.items():
                r = recs[qid]
                if tt != "ALL" and tt not in r["test_type"]:
                    continue
                if (a, args.k) not in d or (b, args.k) not in d:
                    continue
                ma, mb = evaluate(r, d[(a, args.k)], args.k), evaluate(r, d[(b, args.k)], args.k)
                rows.append((ma["recall"], mb["recall"], ma["ans_recall"] or 0.0, mb["ans_recall"] or 0.0,
                             ma["precision"], mb["precision"]))
            x = np.array(rows)
            n = len(x)
            if n < 20:
                continue
            out = []
            for j, name in [(0, "recall"), (2, "ans_recall"), (4, "precision")]:
                diff = x[:, j] - x[:, j + 1]
                boots = [diff[rng.integers(0, n, n)].mean() for _ in range(args.n_boot)]
                lo, hi = np.percentile(boots, [2.5, 97.5])
                p = float(np.mean(np.array(boots) <= 0)) if diff.mean() > 0 else float(np.mean(np.array(boots) >= 0))
                out.append(f"{name}: {x[:, j].mean():.3f} vs {x[:, j+1].mean():.3f} d={diff.mean():+.3f} CI[{lo:+.3f},{hi:+.3f}] p~{p:.4f}")
            print(f"[{a} vs {b}] K={args.k} {tt:20s} n={n} | " + " | ".join(out))


if __name__ == "__main__":
    main()
