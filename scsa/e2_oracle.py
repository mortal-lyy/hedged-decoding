"""E2: is 'hedged > oracle-structure MAP' an artifact of a weak MAP assembly? Compare, at the same budget K:
  topk | oracle_m1 (gold depths, best candidate, top-K fill) | oracle_m5 (gold depths, 5 candidates, top-K fill)
  | oracle_m5_ecd (gold depths, 5 candidates, remaining budget filled by ECD order) | ecd (k5, m20) | star (D2, m3)

python e2_oracle.py --pkl test.pkl --scores scores.pkl --ks 25 50 100 --out e2.json
"""
import argparse, json, pickle
from collections import defaultdict
import numpy as np
from assemble import steiner_star, expected_coverage_assembly, fill, evaluate

PRIOR = [0.74, 0.22, 0.035, 0.004, 0.001]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--scores", required=True); ap.add_argument("--ks", nargs="+", type=int, default=[25, 50, 100]); ap.add_argument("--out", required=True)
    args = ap.parse_args()
    recs = pickle.load(open(args.pkl, "rb")); scores = pickle.load(open(args.scores, "rb"))
    per = defaultdict(lambda: defaultdict(list)); perq = defaultdict(dict)
    for qi, rec in enumerate(recs):
        s = scores.get(rec["id"])
        if s is None or len(s) == 0 or rec["gold_mask"].sum() == 0 or not rec["seed_ids"]:
            continue
        h, t, n, seeds = rec["h"], rec["t"], len(rec["ent_labels"]), rec["seed_ids"]
        gd = [x if x >= 1 else 2 for x in rec["sketch"]["seed_depths"]]
        prior = np.array([PRIOR] * len(seeds)); K = max(args.ks)
        ecd = expected_coverage_assembly(h, t, s, seeds, prior, n, 20, K, 5)
        o1 = steiner_star(h, t, s, seeds, gd, n, 1); o5 = steiner_star(h, t, s, seeds, gd, n, 5)
        seen = set(o5); o5e = list(o5) + [x for x in ecd if x not in seen]
        orders = {"topk": [int(i) for i in np.argsort(-s)], "oracle_m1": o1, "oracle_m5": o5, "oracle_m5_ecd": o5e, "ecd": ecd,
                  "star": steiner_star(h, t, s, seeds, [2] * len(seeds), n, 3)}
        for name, order in orders.items():
            for K in args.ks:
                sel = order[:K] if name == "topk" else fill(order, s, K); mt = evaluate(rec, sel, K)
                perq[rec["id"]][(name, K)] = mt["recall"]
                for tt in list(rec["test_type"]) + ["ALL"]:
                    per[(name, K, tt)]["recall"].append(mt["recall"]); per[(name, K, tt)]["ans"].append(mt["ans_recall"] or 0.0)
        if qi % 300 == 0:
            print(qi, flush=True)
    names = ["topk", "oracle_m1", "oracle_m5", "oracle_m5_ecd", "ecd", "star"]; out = {}
    for tt in ("ALL", "unseen_graph_type", "in_distribution", "unseen_relation_type"):
        print(f"\n{tt} (recall/ansR), n={len(per[('topk', args.ks[0], tt)]['recall'])}")
        for K in args.ks:
            print(f"  K={K:4d} " + " ".join(f"{nm}:{np.mean(per[(nm, K, tt)]['recall']):.3f}/{np.mean(per[(nm, K, tt)]['ans']):.3f}" for nm in names))
            out[f"{K}|{tt}"] = {nm: dict(recall=float(np.mean(per[(nm, K, tt)]["recall"])), ans=float(np.mean(per[(nm, K, tt)]["ans"]))) for nm in names}
    rng = np.random.default_rng(0); ids = list(perq)
    print("\npaired bootstrap ALL:")
    for K in args.ks:
        for a, b_ in (("ecd", "oracle_m1"), ("ecd", "oracle_m5"), ("oracle_m5_ecd", "oracle_m5"), ("oracle_m5_ecd", "ecd"), ("star", "oracle_m1")):
            d = np.array([perq[i][(a, K)] - perq[i][(b_, K)] for i in ids]); bb = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
            print(f"  K={K} {a} - {b_}: {d.mean():+.4f} [{np.percentile(bb,2.5):+.4f},{np.percentile(bb,97.5):+.4f}]")
            out[f"boot|{K}|{a}-{b_}"] = dict(d=float(d.mean()), lo=float(np.percentile(bb, 2.5)), hi=float(np.percentile(bb, 97.5)))
    json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
