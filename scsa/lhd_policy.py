# -*- coding: utf-8 -*-
"""LHD-policy: learned choice of the hedging configuration per question.
A configuration c = (structures used, candidates per structure m, answer temperature tau) fixes the hypothesis weights
inside the hedged-decoding framework; the per-question recall of every configuration is precomputed (lhd_oracle.py grid).
The policy maps label-free question features -> distribution over configurations and is trained to maximise the expected
decoded recall@K; at test time the argmax configuration is decoded exactly (expected-coverage greedy + top-K fill).

python lhd_policy.py train --grid g1.json,g2.json --feats f1.pkl,f2.pkl --val-grid gv.json --val-feats fv.pkl --out pol.pt
python lhd_policy.py select --grid gtest.json --feats ftest.pkl --pkl test.pkl --scores s.pkl --ckpt pol.pt --out sel.pkl --metrics m.json [--ref-sel --ref-vhd --fixed-cfg]
"""
import argparse, json, os, pickle, random, time
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from assemble import fill, evaluate
from lhd_train import fixed_order, cls

KS = (25, 50, 100)


def qvec(q):
    """question-level feature vector: stored qfeats + aggregates of the hypothesis set"""
    hy = q["hyps"]; qf = q["qfeats"]
    if not hy: return np.concatenate([qf, np.zeros(10, dtype=np.float32)])
    X = np.stack([h["feats"] for h in hy])
    u3 = X[:, 2] > 0.5
    agg = [X[:, 3].min(), np.sort(X[:, 3])[min(4, len(X) - 1)] - X[:, 3].min(), X[u3, 3].min() - X[:, 3].min() if u3.any() else 0.0,
           u3.mean(), X[:, 7].mean(), X[:, 8].mean(), X[:, 11].mean(), X[:, 15].mean(), X[:, 16].mean(), X[:, 17].mean()]
    return np.concatenate([qf, np.array(agg, dtype=np.float32)])


def load(grid_paths, feat_paths):
    G = {}; Fd = {}
    for p in grid_paths.split(","):
        G.update(json.load(open(p))["per_question"])
    for p in feat_paths.split(","):
        Fd.update(pickle.load(open(p, "rb")))
    cfgs = None; X = []; R = {K: [] for K in KS}; ids = []
    for qid, g in G.items():
        q = Fd.get(int(qid)) or Fd.get(qid)
        if q is None: continue
        if cfgs is None: cfgs = sorted({k.rsplit("|", 1)[0] for k in g["grid"]})
        X.append(qvec(q)); ids.append(int(qid))
        for K in KS: R[K].append([g["grid"][f"{c}|{K}"] for c in cfgs])
    return cfgs, np.stack(X).astype(np.float32), {K: np.array(v, dtype=np.float32) for K, v in R.items()}, ids


class Policy(nn.Module):
    def __init__(self, d, n_cfg, hid=64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU())
        self.heads = nn.ModuleDict({str(K): nn.Linear(hid, n_cfg) for K in KS})

    def forward(self, x):
        h = self.body(x)
        return {K: self.heads[str(K)](h) for K in KS}


def train(args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    cfgs, X, R, _ = load(args.grid, args.feats); _, Xv, Rv, _ = load(args.val_grid, args.val_feats)
    if args.hard_only:
        keep = np.array([any(R[K][i].max() > R[K][i].min() + 1e-6 for K in KS) for i in range(len(X))])
        print(f"hard-only: keeping {keep.sum()} of {len(X)} training questions where configurations differ")
        X = X[keep]; R = {K: v[keep] for K, v in R.items()}
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt = torch.from_numpy((X - mu) / sd); Rt = {K: torch.from_numpy(v) for K, v in R.items()}
    Xvt = torch.from_numpy((Xv - mu) / sd)
    model = Policy(X.shape[1], len(cfgs), args.hid); opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_fixed = {K: (cfgs[int(Rv[K].mean(0).argmax())], float(Rv[K].mean(0).max())) for K in KS}
    oracle = {K: float(Rv[K].max(1).mean()) for K in KS}
    print(f"train {len(X)} val {len(Xv)} | configs {len(cfgs)} | val best fixed " + " ".join(f"K={K}:{c}={v:.4f}" for K, (c, v) in best_fixed.items()) +
          " | val oracle " + " ".join(f"K={K}:{v:.4f}" for K, v in oracle.items()), flush=True)
    best = -1
    for ep in range(args.epochs):
        model.train(); perm = torch.randperm(len(Xt)); tot = 0.0
        for i in range(0, len(perm), args.bs):
            idx = perm[i:i + args.bs]; out = model(Xt[idx])
            loss = 0.0
            for K in KS:
                p = F.softmax(out[K] / args.temp, 1)
                loss = loss - (p * Rt[K][idx]).sum(1).mean()          # expected recall
                loss = loss + args.ent * (p * torch.log(p + 1e-9)).sum(1).mean()  # entropy bonus (keeps exploration early)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        model.eval()
        with torch.no_grad():
            out = model(Xvt)
            val = {K: float(Rv[K][np.arange(len(Xv)), out[K].argmax(1).numpy()].mean()) for K in KS}
        print(f"epoch {ep} loss {tot:.3f} val argmax recall " + " ".join(f"K={K}:{v:.4f}" for K, v in val.items()), flush=True)
        if val[args.select_k] > best:
            best = val[args.select_k]
            torch.save({"state": model.state_dict(), "mu": mu, "sd": sd, "cfgs": cfgs, "hid": args.hid, "val": val}, args.out)
    print(f"best val recall@{args.select_k} {best:.4f} (best fixed {best_fixed[args.select_k][1]:.4f}, oracle {oracle[args.select_k]:.4f}) -> {args.out}")


def select(args):
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False); cfgs = ck["cfgs"]
    _, X, R, ids = load(args.grid, args.feats)
    model = Policy(X.shape[1], len(cfgs), ck["hid"]); model.load_state_dict(ck["state"]); model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy((X - ck["mu"]) / ck["sd"]))
    choice = {K: out[K].argmax(1).numpy() for K in KS}
    feats = {}
    for p in args.feats.split(","): feats.update(pickle.load(open(p, "rb")))
    recs = {r["id"]: r for r in pickle.load(open(args.pkl, "rb"))}; scores = pickle.load(open(args.scores, "rb"))
    ref = pickle.load(open(args.ref_sel, "rb")) if args.ref_sel else {}; refv = pickle.load(open(args.ref_vhd, "rb")) if args.ref_vhd else {}
    fixed_cfg = (json.load(open(args.fixed_cfg)) if (args.fixed_cfg and os.path.exists(args.fixed_cfg)) else json.loads(args.fixed_cfg)) if args.fixed_cfg else {}
    sels = {}; per = defaultdict(dict); chosen = defaultdict(lambda: defaultdict(int))
    for i, qid in enumerate(ids):
        q = feats[qid]; rec = recs[qid]; s = scores[qid]; sels[qid] = {}
        for K in KS:
            c = cfgs[choice[K][i]]; chosen[K][c] += 1
            sel = fill(fixed_order(q, c), s, K); sels[qid][("lhd", K)] = sel; per[qid][("lhd", K)] = evaluate(rec, sel, K)["recall"]
            per[qid][("oracle", K)] = float(R[K][i].max())
            if str(K) in fixed_cfg:
                fs = fill(fixed_order(q, fixed_cfg[str(K)]), s, K); sels[qid][("fixed", K)] = fs; per[qid][("fixed", K)] = evaluate(rec, fs, K)["recall"]
            if qid in ref:
                for st in ("topk", "star", "mix", "ecd"): per[qid][(st, K)] = evaluate(rec, ref[qid][(st, K)], K)["recall"]
            if qid in refv and ("vhd3", K) in refv[qid]: per[qid][("vhd", K)] = evaluate(rec, refv[qid][("vhd3", K)], K)["recall"]
    pickle.dump(sels, open(args.out, "wb"), protocol=4)
    rng = np.random.default_rng(0); outm = {"by_split": {}, "by_class": {}, "chosen": {K: dict(v) for K, v in chosen.items()}}
    names = ["topk", "star", "mix", "ecd", "fixed", "vhd", "lhd", "oracle"]
    for K in KS:
        for tt in ("ALL", "in_distribution", "unseen_relation_type", "unseen_graph_type"):
            qs = [q for q in per if tt == "ALL" or tt in recs[q]["test_type"]]
            if not qs: continue
            row = {st: float(np.mean([per[q][(st, K)] for q in qs if (st, K) in per[q]])) for st in names if any((st, K) in per[q] for q in qs)}
            for b in ("star", "ecd", "fixed", "vhd"):
                pair = [(per[q][("lhd", K)], per[q][(b, K)]) for q in qs if (b, K) in per[q]]
                if not pair: continue
                d = np.array([x - y for x, y in pair]); boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
                row[f"lhd-{b}"] = [float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
            outm["by_split"][f"{K}|{tt}"] = row
            print(f"K={K:3d} {tt:20s} n={len(qs):4d} " + " ".join(f"{st}={row[st]:.3f}" for st in names if st in row) + " | " +
                  " ".join(f"{k} {v[0]:+.3f}[{v[1]:+.3f},{v[2]:+.3f}]" for k, v in row.items() if k.startswith("lhd-")))
    byc = defaultdict(lambda: defaultdict(list))
    for q in per:
        c = cls(recs[q])
        for st in names:
            if (st, 50) in per[q]: byc[c][st].append(per[q][(st, 50)])
    for c in sorted(byc):
        outm["by_class"][c] = {st: float(np.mean(v)) for st, v in byc[c].items()} | {"n": len(byc[c]["lhd"])}
        print(f"class {c:16s} n={len(byc[c]['lhd']):4d} " + " ".join(f"{st}={np.mean(v):.3f}" for st, v in byc[c].items()))
    for K in KS:
        top = sorted(chosen[K].items(), key=lambda kv: -kv[1])[:6]
        print(f"K={K} chosen configurations: " + ", ".join(f"{c}:{n}" for c, n in top))
    if args.metrics: json.dump(outm, open(args.metrics, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("train")
    a.add_argument("--grid", required=True); a.add_argument("--feats", required=True); a.add_argument("--val-grid", required=True); a.add_argument("--val-feats", required=True)
    a.add_argument("--out", required=True); a.add_argument("--epochs", type=int, default=60); a.add_argument("--lr", type=float, default=1e-3); a.add_argument("--bs", type=int, default=64)
    a.add_argument("--hid", type=int, default=64); a.add_argument("--temp", type=float, default=1.0); a.add_argument("--ent", type=float, default=0.01)
    a.add_argument("--seed", type=int, default=0); a.add_argument("--select-k", type=int, default=50); a.add_argument("--hard-only", action="store_true")
    b = sub.add_parser("select")
    b.add_argument("--grid", required=True); b.add_argument("--feats", required=True); b.add_argument("--pkl", required=True); b.add_argument("--scores", required=True)
    b.add_argument("--ckpt", required=True); b.add_argument("--out", required=True); b.add_argument("--metrics", default=None)
    b.add_argument("--ref-sel", default=None); b.add_argument("--ref-vhd", default=None); b.add_argument("--fixed-cfg", default=None)
    args = ap.parse_args()
    train(args) if args.cmd == "train" else select(args)
