"""Hyperparameter selection for decoding strategies on the VALIDATION set only.
Grid over: star D; prior-mixture (k, m); ECD (k, m); HHR tau. Reports recall@K per config and the best config per K.

python tune_decoding.py --pkl val.pkl --scores scores_val.pkl --feats feats_val.pkl --ckpt rerank.pt --out tuning.json
"""
import argparse, json, pickle, time
from collections import defaultdict
import numpy as np
import torch
from assemble import steiner_star, mixture_assembly, expected_coverage_assembly, fill, evaluate
from hyp_rerank import Reranker

PRIOR = [0.74, 0.22, 0.035, 0.004, 0.001]


def run_config(recs, scores, name, fn, ks):
    agg = defaultdict(list)
    for rec in recs:
        s = scores.get(rec["id"])
        if s is None or len(s) == 0 or rec["gold_mask"].sum() == 0 or not rec["seed_ids"]:
            continue
        order = fn(rec, s)
        for k in ks:
            sel = fill(order, s, k)
            agg[k].append(evaluate(rec, sel, k)["recall"])
    return {k: float(np.mean(v)) for k, v in agg.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--scores", required=True)
    ap.add_argument("--feats", default=None); ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", required=True); ap.add_argument("--ks", nargs="+", type=int, default=[25, 50, 100])
    ap.add_argument("--cfg-out", default=None)
    args = ap.parse_args()
    recs = pickle.load(open(args.pkl, "rb")); scores = pickle.load(open(args.scores, "rb"))
    results = {}
    t0 = time.time()
    # top-K reference
    results["topk"] = run_config(recs, scores, "topk", lambda r, s: [int(i) for i in np.argsort(-s)], args.ks)
    print("topk", results["topk"], flush=True)
    for D in (2, 3, 4):
        for m in (3, 5):
            name = f"star_D{D}_m{m}"
            results[name] = run_config(recs, scores, name, lambda r, s, D=D, m=m: steiner_star(r["h"], r["t"], s, r["seed_ids"], [D] * len(r["seed_ids"]), len(r["ent_labels"]), m), args.ks)
            print(name, results[name], f"{time.time()-t0:.0f}s", flush=True)
    for k in (3, 5):
        for m in (3, 5, 10):
            name = f"mix_k{k}_m{m}"
            results[name] = run_config(recs, scores, name, lambda r, s, k=k, m=m: mixture_assembly(r["h"], r["t"], s, r["seed_ids"], np.array([PRIOR] * len(r["seed_ids"])), len(r["ent_labels"]), m, max(args.ks), k), args.ks)
            print(name, results[name], f"{time.time()-t0:.0f}s", flush=True)
    for m in (5, 10, 20):
        name = f"ecd_k5_m{m}"
        results[name] = run_config(recs, scores, name, lambda r, s, m=m: expected_coverage_assembly(r["h"], r["t"], s, r["seed_ids"], np.array([PRIOR] * len(r["seed_ids"])), len(r["ent_labels"]), m, max(args.ks), 5), args.ks)
        print(name, results[name], f"{time.time()-t0:.0f}s", flush=True)
    if args.feats and args.ckpt:
        feats = pickle.load(open(args.feats, "rb"))
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False); mu, sd = ck["mu"], ck["sd"]
        model = Reranker(); model.load_state_dict(ck["state"]); model.eval()
        logits_cache = {}
        with torch.no_grad():
            for qid, hy in feats.items():
                x = torch.from_numpy((np.stack([h["feats"] for h in hy]) - mu) / sd)
                logits_cache[qid] = model(x).numpy()
        for tau in (0.25, 0.5, 1.0, 2.0):
            def fn(r, s, tau=tau):
                hy = feats.get(r["id"]); lg = logits_cache.get(r["id"])
                if not hy:
                    return [int(i) for i in np.argsort(-s)]
                w = np.exp((lg - lg.max()) / tau); w /= w.sum()
                gain = defaultdict(float)
                for hyp, wt in zip(hy, w):
                    for tid in hyp["triples"]:
                        gain[tid] += wt / len(hyp["triples"])
                return [tid for tid, _ in sorted(gain.items(), key=lambda kv: -kv[1])]
            name = f"hhr_tau{tau}"
            results[name] = run_config(recs, scores, name, fn, args.ks)
            print(name, results[name], f"{time.time()-t0:.0f}s", flush=True)
    json.dump({k: {str(kk): vv for kk, vv in v.items()} for k, v in results.items()}, open(args.out, "w"), indent=1)
    print("\n== best config per K (validation) ==")
    cfg_out = {}
    for k in args.ks:
        entry = {}
        for fam in ("star", "mix", "ecd", "hhr"):
            cands = {n: v[k] for n, v in results.items() if n.startswith(fam)}
            if cands:
                b = max(cands, key=cands.get); print(f"K={k:4d} {fam:5s} best {b:16s} recall {cands[b]:.3f}")
                parts = b.split("_")
                if fam == "star":
                    entry["star"] = {"D": int(parts[1][1:]), "m": int(parts[2][1:])}
                elif fam == "mix":
                    entry["mix"] = {"k": int(parts[1][1:]), "m": int(parts[2][1:])}
                elif fam == "ecd":
                    entry["ecd"] = {"k": int(parts[1][1:]), "m": int(parts[2][1:])}
                else:
                    entry["hhr"] = {"tau": float(parts[1][3:])}
        cfg_out[str(k)] = entry
    if args.cfg_out:
        json.dump(cfg_out, open(args.cfg_out, "w"), indent=1); print("cfg written", args.cfg_out)


if __name__ == "__main__":
    main()
