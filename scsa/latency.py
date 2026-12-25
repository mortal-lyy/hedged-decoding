"""Item 7: wall-clock latency of decoding strategies per question (CPU), excluding scorer inference, and scorer inference
time on GPU. Reports mean/median seconds and triples/sec.

python latency.py --pkl test.pkl --scores scores.pkl --feats feats_test.pkl --ckpt rerank2_s42.pt --n 300
"""
import argparse, pickle, time
from collections import defaultdict
import numpy as np
import torch
from assemble import steiner_star, mixture_assembly, expected_coverage_assembly, fill
from hyp_rerank import build_hyps, Reranker
from retriever import EmbCache, Retriever, to_tensors

PRIOR = [0.74, 0.22, 0.035, 0.004, 0.001]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--scores", required=True); ap.add_argument("--feats", default=None)
    ap.add_argument("--ckpt", required=True); ap.add_argument("--scorer-ckpt", default=None); ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    recs = pickle.load(open(args.pkl, "rb"))[: args.n]; scores = pickle.load(open(args.scores, "rb"))
    cache = EmbCache(args.emb_dir)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False); mu, sd = ck["mu"], ck["sd"]
    rr = Reranker(); rr.load_state_dict(ck["state"]); rr.eval()
    T = defaultdict(list); sizes = []
    # scorer inference time (GPU) if checkpoint given
    if args.scorer_ckpt:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        sk = torch.load(args.scorer_ckpt, map_location="cpu"); model = Retriever(sk["dim"]).to(device); model.load_state_dict(sk["state"]); model.eval()
        with torch.no_grad():
            for rec in recs:
                t0 = time.perf_counter(); h, r, t, q, ent, rel, topic = to_tensors(rec, cache, device); _ = model(h, r, t, q, ent, rel, topic)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                T["scorer_inference"].append(time.perf_counter() - t0)
    for rec in recs:
        s = scores.get(rec["id"])
        if s is None or len(s) == 0 or not rec["seed_ids"]:
            continue
        h, t, n, seeds = rec["h"], rec["t"], len(rec["ent_labels"]), rec["seed_ids"]; sizes.append(len(h))
        t0 = time.perf_counter(); _ = [int(i) for i in np.argsort(-s)[:100]]; T["topk"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); o = steiner_star(h, t, s, seeds, [2] * len(seeds), n, 3); fill(o, s, 100); T["star_D2_m3"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); o = mixture_assembly(h, t, s, seeds, np.array([PRIOR] * len(seeds)), n, 5, 100, 3); fill(o, s, 100); T["mix_k3_m5"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); o = expected_coverage_assembly(h, t, s, seeds, np.array([PRIOR] * len(seeds)), n, 20, 100, 5); fill(o, s, 100); T["ecd_k5_m20"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); hy = build_hyps(rec, s, cache, 5, 20)
        if hy:
            x = torch.from_numpy((np.stack([hh["feats"] for hh in hy]) - mu) / sd)
            with torch.no_grad():
                lg = rr(x).numpy()
            w = np.exp((lg - lg.max()) / 0.25); w /= w.sum(); gain = defaultdict(float)
            for hh, wt in zip(hy, w):
                for tid in hh["triples"]:
                    gain[tid] += wt / len(hh["triples"])
            o = [tid for tid, _ in sorted(gain.items(), key=lambda kv: -kv[1])]; fill(o, s, 100)
        T["hhr_k5_m20"].append(time.perf_counter() - t0)
    print(f"questions {len(sizes)}, mean edges {np.mean(sizes):.0f}")
    for k, v in T.items():
        print(f"{k:18s} mean {np.mean(v)*1000:8.1f} ms  median {np.median(v)*1000:8.1f} ms  p95 {np.percentile(v,95)*1000:8.1f} ms")


if __name__ == "__main__":
    main()
