"""Final test evaluation with decoding hyperparameters chosen on validation (Item 1 protocol).
Configs per K are passed via --cfg JSON. Computes recall/ans_recall per test_type, paired bootstrap vs topk and vs the
hedged baseline, and saves selections for the reader.

python final_eval.py --pkl test.pkl --scores scores_gold_s42.pkl --feats feats_test.pkl --ckpt rerank.pt --cfg cfg.json --out-prefix final_s42
"""
import argparse, json, pickle, time
from collections import defaultdict
import numpy as np
import torch
from assemble import steiner_star, mixture_assembly, expected_coverage_assembly, fill, evaluate
from hyp_rerank import Reranker

PRIOR = [0.74, 0.22, 0.035, 0.004, 0.001]


def hhr_order(hy, lg, tau):
    w = np.exp((lg - lg.max()) / tau); w /= w.sum()
    gain = defaultdict(float)
    for hyp, wt in zip(hy, w):
        for tid in hyp["triples"]:
            gain[tid] += wt / len(hyp["triples"])
    return [tid for tid, _ in sorted(gain.items(), key=lambda kv: -kv[1])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--scores", required=True)
    ap.add_argument("--feats", default=None); ap.add_argument("--ckpt", default=None)
    ap.add_argument("--cfg", required=True); ap.add_argument("--out-prefix", required=True)
    args = ap.parse_args()
    cfg = json.load(open(args.cfg))
    recs = pickle.load(open(args.pkl, "rb")); scores = pickle.load(open(args.scores, "rb"))
    use_hhr = bool(args.feats and args.ckpt)
    feats = pickle.load(open(args.feats, "rb")) if use_hhr else {}
    logits = {}
    if use_hhr:
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False); mu, sd = ck["mu"], ck["sd"]
        model = Reranker(feat_idx=ck.get("feat_idx")); model.load_state_dict(ck["state"]); model.eval()
        with torch.no_grad():
            for qid, hy in feats.items():
                logits[qid] = model(torch.from_numpy((np.stack([h["feats"] for h in hy]) - mu) / sd)).numpy()
    names = ("topk", "star", "mix", "ecd", "hhr") if use_hhr else ("topk", "star", "mix", "ecd")
    pairs = (("hhr", "topk"), ("hhr", "mix"), ("mix", "topk"), ("hhr", "ecd")) if use_hhr else (("star", "topk"), ("mix", "topk"), ("ecd", "topk"), ("ecd", "star"))
    per_q = defaultdict(dict)  # qid -> (strategy,K) -> metrics
    sels = {}
    t0 = time.time()
    for qi, rec in enumerate(recs):
        s = scores.get(rec["id"])
        if s is None or len(s) == 0 or rec["gold_mask"].sum() == 0 or not rec["seed_ids"]:
            continue
        h, t, n, seeds = rec["h"], rec["t"], len(rec["ent_labels"]), rec["seed_ids"]
        sels[rec["id"]] = {}
        for K, c in cfg.items():
            K = int(K)
            orders = {"topk": [int(i) for i in np.argsort(-s)]}
            orders["star"] = steiner_star(h, t, s, seeds, [c["star"]["D"]] * len(seeds), n, c["star"]["m"])
            orders["mix"] = mixture_assembly(h, t, s, seeds, np.array([PRIOR] * len(seeds)), n, c["mix"]["m"], K, c["mix"]["k"])
            orders["ecd"] = expected_coverage_assembly(h, t, s, seeds, np.array([PRIOR] * len(seeds)), n, c["ecd"]["m"], K, c["ecd"]["k"])
            hy = feats.get(rec["id"])
            if use_hhr:
                orders["hhr"] = hhr_order(hy, logits[rec["id"]], c["hhr"]["tau"]) if hy else orders["topk"]
            for name, order in orders.items():
                sel = order[:K] if name == "topk" else fill(order, s, K)
                sels[rec["id"]][(name, K)] = sel
                per_q[rec["id"]][(name, K)] = evaluate(rec, sel, K)
        if qi % 300 == 0:
            print(qi, f"{time.time()-t0:.0f}s", flush=True)
    pickle.dump(sels, open(args.out_prefix + "_sel.pkl", "wb"), protocol=4)
    # tables + bootstrap
    rng = np.random.default_rng(0)
    out = {}
    for K in cfg:
        K = int(K)
        for tt in ["ALL", "in_distribution", "unseen_relation_type", "unseen_graph_type"]:
            ids = [r["id"] for r in recs if r["id"] in per_q and (tt == "ALL" or tt in r["test_type"])]
            if len(ids) < 20:
                continue
            row = {}
            for name in names:
                rec_ = np.array([per_q[i][(name, K)]["recall"] for i in ids]); ans = np.array([per_q[i][(name, K)]["ans_recall"] or 0.0 for i in ids])
                row[name] = dict(recall=float(rec_.mean()), ans_recall=float(ans.mean()))
            for a, b in pairs:
                d = np.array([per_q[i][(a, K)]["recall"] - per_q[i][(b, K)]["recall"] for i in ids])
                boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
                row[f"{a}-{b}"] = dict(d=float(d.mean()), lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)))
            out[f"{K}|{tt}"] = row
            p0, p1 = pairs[0], pairs[1]
            print(f"K={K:4d} {tt:20s} n={len(ids):4d} " + " ".join(f"{nm}:{row[nm]['recall']:.3f}/{row[nm]['ans_recall']:.3f}" for nm in names)
                  + " | " + " ".join(f"{a}-{b} {row[f'{a}-{b}']['d']:+.3f}[{row[f'{a}-{b}']['lo']:+.3f},{row[f'{a}-{b}']['hi']:+.3f}]" for a, b in pairs))
    json.dump(out, open(args.out_prefix + "_metrics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
