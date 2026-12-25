# -*- coding: utf-8 -*-
"""LHD: learned hedged decoding. A small set network maps hypothesis features -> weights w(z,a) and a per-question
temperature (hedge width); triples are then selected by the exact expected-coverage greedy (g(e) = sum_h w_h / |Pi_h|).
Training objective = decoded recall@K (soft top-K surrogate), or the HHR-style answer-label listwise loss for contrast.

python lhd_train.py train --feats f1.pkl,f2.pkl --val-feats fv.pkl --val-pkl hardval.pkl --val-scores s.pkl --out lhd.pt [--objective recall|label] [--no-temp]
python lhd_train.py select --feats ftest.pkl --pkl test.pkl --scores s.pkl --ckpt lhd.pt --out sel_lhd.pkl --ref-sel final2_s42_sel.pkl --ref-vhd sel_vhd_s42.pkl --metrics m.json
"""
import argparse, json, os, pickle, random, time
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from assemble import fill, evaluate

KS = (25, 50, 100)


class LHD(nn.Module):
    """set network over hypotheses. structured=True: logit_i = -a(q)*cost_i + b(q)*log_pz_i + r_i, where a(q)>0 is the learned
    hedge sharpness (inverse temperature), b(q) the learned trust in the structure prior and r_i a small residual from all
    features; structured=False: free logits with a per-question temperature head."""
    def __init__(self, d_h, d_q, hid=64, use_temp=True, structured=False, cost_idx=3, pz_idx=0):
        super().__init__()
        self.use_temp, self.structured, self.cost_idx, self.pz_idx = use_temp, structured, cost_idx, pz_idx
        self.phi = nn.Sequential(nn.Linear(d_h, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU())
        self.ctx = nn.Sequential(nn.Linear(2 * hid + d_q, hid), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(2 * hid, hid), nn.ReLU(), nn.Linear(hid, 1))
        self.temp = nn.Linear(hid, 1)
        self.ab = nn.Linear(hid, 2)
        if structured:
            nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
            nn.init.zeros_(self.ab.weight); self.ab.bias.data = torch.tensor([np.log(np.e - 1.0), np.log(np.e - 1.0)], dtype=torch.float32)  # softplus -> 1, 1

    def forward(self, X, q, raw=None):
        h = self.phi(X); c = self.ctx(torch.cat([h.mean(0), h.max(0).values, q]))
        r = self.head(torch.cat([h, c.unsqueeze(0).expand(len(h), -1)], 1)).squeeze(-1)
        if self.structured:
            ab = F.softplus(self.ab(c)) + 0.05
            cost = raw[:, self.cost_idx]; lpz = raw[:, self.pz_idx]
            logit = -ab[0] * (cost - cost.min()) + ab[1] * lpz + r
            return F.softmax(logit, 0), logit, ab[0]
        T = F.softplus(self.temp(c)) + 0.2 if self.use_temp else torch.ones(1, device=X.device)
        return F.softmax(r / T, 0), r, T.squeeze()


def tensorize(q, device):
    """per-question tensors: X (n_h,d), qf (d_q), M (U,n_h) incidence / |Pi|, gold index into U, labels"""
    hy = q["hyps"]
    if not hy: return None
    X = torch.from_numpy(np.stack([h["feats"] for h in hy]))
    if DROP_FEATS: X[:, DROP_FEATS] = 0.0
    tid_index = {}
    rows, cols, vals = [], [], []
    for j, h in enumerate(hy):
        for t in h["tids"]:
            i = tid_index.setdefault(t, len(tid_index)); rows.append(i); cols.append(j); vals.append(1.0 / len(h["tids"]))
    M = torch.zeros(len(tid_index), len(hy)); M[rows, cols] = torch.tensor(vals)
    gold_idx = torch.tensor([tid_index[t] for t in q["gold"] if t in tid_index], dtype=torch.long)
    y = torch.tensor([h["label"] for h in hy], dtype=torch.float32)
    U_tids = torch.tensor(sorted(tid_index, key=tid_index.get), dtype=torch.long)
    return dict(X=X.to(device), q=torch.from_numpy(q["qfeats"]).to(device), M=M.to(device), gold=gold_idx.to(device), y=y.to(device), n_gold=q["n_gold"], U=U_tids)


def recall_loss(g, gold_idx, n_gold, ks=KS, beta=0.2):
    loss = 0.0; used = 0
    for K in ks:
        if len(g) <= K or len(gold_idx) == 0: continue
        theta = torch.topk(g, K).values[-1].detach()
        soft = torch.sigmoid((g - theta) / (beta * theta + 1e-9))
        loss = loss - soft[gold_idx].sum() / n_gold; used += 1
    return (loss / used) if used else None


def triple_listwise_loss(g, gold_idx, beta=0.1):
    """-mean_{gold triples} log softmax(g / (beta * max g)): pushes the gain of every reference triple above the others"""
    if len(gold_idx) == 0: return None
    lp = F.log_softmax(g / (beta * g.max().detach() + 1e-9), 0)
    return -lp[gold_idx].mean()


def uniform_recall50(T, s, rec):
    """exact recall@50 under uniform hypothesis weights (used to keep only training questions that are not already solved)"""
    w = torch.full((T["X"].shape[0],), 1.0 / T["X"].shape[0], device=T["X"].device)
    return evaluate(rec, fill(order_from(w, T["M"], T["U"]), s, 50), 50)["recall"]


EPS_INCLUDE = 0.0   # hypothesis-level inclusion threshold relative to the largest weight (set from args)
DROP_FEATS = []     # hypothesis feature columns zeroed out (ablation; set from args / checkpoint)


def include_mask(w, eps, soft=False, sharp=0.3):
    """hypotheses whose weight is below eps * max weight are excluded (their triples go to the top-K fill instead of
    polluting the tail of the ranking). soft=True gives a differentiable sigmoid mask for training."""
    if eps <= 0: return torch.ones_like(w)
    thr = torch.log(w.max().detach() * eps + 1e-12)
    if soft: return torch.sigmoid((torch.log(w + 1e-12) - thr) / sharp)
    return (torch.log(w + 1e-12) >= thr).float()


def order_from(w, M, U, eps=None):
    eps = EPS_INCLUDE if eps is None else eps
    m = include_mask(w, eps)
    g = (M @ (w * m)).detach().cpu().numpy()
    keep = np.nonzero(g > 0)[0]
    return [int(U[i]) for i in keep[np.argsort(-g[keep])]]


def exact_eval(model, feats, recs, scores, mu, sd, qmu, qsd, device, ks=KS):
    model.eval(); out = defaultdict(list); temps = []
    with torch.no_grad():
        for qid, q in feats.items():
            if qid not in recs or qid not in scores: continue
            T = tensorize(q, device)
            rec = recs[qid]; s = scores[qid]
            if T is None:
                order = []
            else:
                w, _, temp = model((T["X"] - mu) / sd, (T["q"] - qmu) / qsd, T["X"]); order = order_from(w, T["M"], T["U"]); temps.append(float(temp))
            for K in ks:
                out[K].append(evaluate(rec, fill(order, s, K), K)["recall"])
    return {K: float(np.mean(v)) for K, v in out.items()}, float(np.mean(temps)) if temps else float("nan")


def load_feats(paths):
    d = {}
    for p in paths.split(","):
        d.update(pickle.load(open(p, "rb")))
    return d


def stats(feats, n=4000):
    keys = list(feats.keys()); random.shuffle(keys)
    X = np.concatenate([np.stack([h["feats"] for h in feats[k]["hyps"]]) for k in keys[:n] if feats[k]["hyps"]])
    Q = np.stack([feats[k]["qfeats"] for k in keys[:n]])
    return X.mean(0), X.std(0) + 1e-6, Q.mean(0), Q.std(0) + 1e-6


def train(args):
    global EPS_INCLUDE, DROP_FEATS
    EPS_INCLUDE = args.eps; DROP_FEATS = list(args.drop_feats)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    tr = load_feats(args.feats); va = load_feats(args.val_feats)
    if args.max_train:
        keys = list(tr.keys()); random.shuffle(keys); tr = {k: tr[k] for k in keys[: args.max_train]}
    vrecs = {r["id"]: r for r in pickle.load(open(args.val_pkl, "rb"))}; vscores = pickle.load(open(args.val_scores, "rb"))
    mu, sd, qmu, qsd = stats(tr)
    mu_t, sd_t, qmu_t, qsd_t = [torch.from_numpy(x).to(device) for x in (mu, sd, qmu, qsd)]
    d_h = len(mu); d_q = len(qmu)
    model = LHD(d_h, d_q, args.hid, use_temp=not args.no_temp, structured=args.structured).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    # pre-tensorize training questions (drop questions that give no gradient: no gold in hypothesis triples)
    data = []; n_easy = 0
    trecs = {}; tscores = {}
    if args.hard_only:
        for p in args.train_pkls.split(","): trecs.update({r["id"]: r for r in pickle.load(open(p, "rb"))})
        for p in args.train_scores.split(","): tscores.update(pickle.load(open(p, "rb")))
    for qid, q in tr.items():
        T = tensorize(q, "cpu")
        if T is None or (args.objective != "label" and len(T["gold"]) == 0) or (args.objective == "label" and T["y"].sum() == 0): continue
        if args.hard_only and qid in trecs and qid in tscores and uniform_recall50(T, tscores[qid], trecs[qid]) >= 0.999:
            n_easy += 1; continue
        data.append(T)
    todev = lambda T: {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in T.items()}
    print(f"train questions {len(tr)} usable {len(data)} (dropped as already solved: {n_easy}) | val {len(va)} | objective {args.objective} structured {args.structured} temp {not args.no_temp} | d_h {d_h} d_q {d_q}", flush=True)
    v0, _ = exact_eval(model, va, vrecs, vscores, mu_t, sd_t, qmu_t, qsd_t, device)
    print("epoch -1 (init) val recall", {k: round(v, 4) for k, v in v0.items()}, flush=True)
    best = -1
    for ep in range(args.epochs):
        model.train(); random.shuffle(data); tot = 0.0; nb = 0; t0 = time.time()
        opt.zero_grad(); acc = 0
        for T0 in data:
            T = todev(T0)
            w, logit, temp = model((T["X"] - mu_t) / sd_t, (T["q"] - qmu_t) / qsd_t, T["X"])
            wm = w * include_mask(w, args.eps, soft=True)
            if args.objective == "recall":
                g = T["M"] @ wm
                loss = recall_loss(g, T["gold"], T["n_gold"], ks=tuple(args.train_ks))
            elif args.objective == "triple":
                g = T["M"] @ wm
                loss = triple_listwise_loss(g, T["gold"], args.beta)
            else:
                y = T["y"]; loss = -((y / y.sum()) * F.log_softmax(logit, 0)).sum()
            if loss is None: continue
            (loss / args.accum).backward(); acc += 1; tot += loss.item(); nb += 1
            if acc == args.accum:
                opt.step(); opt.zero_grad(); acc = 0
        if acc: opt.step(); opt.zero_grad()
        val, mt = exact_eval(model, va, vrecs, vscores, mu_t, sd_t, qmu_t, qsd_t, device)
        crit = val[args.select_k]
        print(f"epoch {ep} loss {tot/max(nb,1):.4f} val recall {dict((k, round(v, 4)) for k, v in val.items())} mean T {mt:.3f} {time.time()-t0:.0f}s", flush=True)
        if crit > best:
            best = crit
            torch.save({"state": model.state_dict(), "mu": mu, "sd": sd, "qmu": qmu, "qsd": qsd, "hid": args.hid, "use_temp": not args.no_temp, "structured": args.structured, "eps": args.eps, "drop_feats": DROP_FEATS, "val": val}, args.out)
    print(f"best val recall@{args.select_k} {best:.4f} -> {args.out}")


def cls(r):
    d = r["sketch"]["seed_depths"]; n = len(r["seed_ids"])
    if n == 1: return "1seed_d1" if d[0] <= 1 else ("1seed_chain_d2" if d[0] == 2 else "1seed_chain_d3")
    if n == 2: return "2seed_maxd1" if max(d) <= 1 else "2seed_maxd2"
    return "3+seed"


def fixed_order(q, cfg, m_build=20):
    """fixed-weight special case inside the same hypothesis superset: cfg 'kk|m|tau' (kk structures in prior order or 'u3'),
    w = pz * softmax(-cost/tau within structure); returns greedy triple order"""
    kk, m, tau = cfg.split("|"); m = int(m); tau = float(tau)
    byz = defaultdict(list)
    for h in q["hyps"]:
        f = h["feats"]
        ok = (f[2] > 0.5) if kk == "u3" else (h["z"] < int(kk))
        if ok and f[6] * m_build < m: byz[h["z"]].append(h)
    gain = defaultdict(float)
    for z, hy in byz.items():
        c = np.array([h["feats"][3] for h in hy]); wa = np.exp(-(c - c.min()) / tau); wa /= wa.sum(); pz = float(np.exp(hy[0]["feats"][0]))
        for h, pa in zip(hy, wa):
            for t in h["tids"]: gain[t] += pz * pa / len(h["tids"])
    return [int(t) for t, _ in sorted(gain.items(), key=lambda kv: -kv[1])]


def select(args):
    global EPS_INCLUDE, DROP_FEATS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    EPS_INCLUDE = ck.get("eps", 0.0); DROP_FEATS = list(ck.get("drop_feats", []))
    feats = load_feats(args.feats)
    recs = {r["id"]: r for r in pickle.load(open(args.pkl, "rb"))}; scores = pickle.load(open(args.scores, "rb"))
    model = LHD(len(ck["mu"]), len(ck["qmu"]), ck["hid"], ck["use_temp"], ck.get("structured", False)).to(device); model.load_state_dict(ck["state"]); model.eval()
    mu, sd, qmu, qsd = [torch.from_numpy(ck[k]).to(device) for k in ("mu", "sd", "qmu", "qsd")]
    ref = pickle.load(open(args.ref_sel, "rb")) if args.ref_sel else {}
    refv = pickle.load(open(args.ref_vhd, "rb")) if args.ref_vhd else {}
    fixed_cfg = (json.load(open(args.fixed_cfg)) if (args.fixed_cfg and os.path.exists(args.fixed_cfg)) else json.loads(args.fixed_cfg)) if args.fixed_cfg else {}
    sels = {}; per = defaultdict(dict); temps = {}
    with torch.no_grad():
        for qid, q in feats.items():
            if qid not in recs or qid not in scores: continue
            rec = recs[qid]; s = scores[qid]; T = tensorize(q, device)
            if T is None: order = []; temps[qid] = float("nan")
            else:
                w, logit, temp = model((T["X"] - mu) / sd, (T["q"] - qmu) / qsd, T["X"]); order = order_from(w, T["M"], T["U"]); temps[qid] = float(temp)
            sels[qid] = {}
            if rec["gold_mask"].sum() == 0:
                for K in KS: sels[qid][("lhd", K)] = fill(order, s, K)
                continue
            for K in KS:
                sel = fill(order, s, K); sels[qid][("lhd", K)] = sel; per[qid][("lhd", K)] = evaluate(rec, sel, K)["recall"]
                if str(K) in fixed_cfg:
                    fo = fixed_order(q, fixed_cfg[str(K)]); fs = fill(fo, s, K); sels[qid][("fixed", K)] = fs; per[qid][("fixed", K)] = evaluate(rec, fs, K)["recall"]
                if qid in ref:
                    for st in ("topk", "star", "mix", "ecd"):
                        if (st, K) in ref[qid]: per[qid][(st, K)] = evaluate(rec, ref[qid][(st, K)], K)["recall"]
                if qid in refv and ("vhd3", K) in refv[qid]:
                    per[qid][("vhd", K)] = evaluate(rec, refv[qid][("vhd3", K)], K)["recall"]
    pickle.dump(sels, open(args.out, "wb"), protocol=4)
    rng = np.random.default_rng(0); out = {"by_split": {}, "by_class": {}, "temp": {}}
    names = ["topk", "star", "mix", "ecd", "fixed", "vhd", "lhd"]
    for K in KS:
        for tt in ("ALL", "in_distribution", "unseen_relation_type", "unseen_graph_type"):
            ids = [q for q in per if tt == "ALL" or tt in recs[q]["test_type"]]
            row = {st: float(np.mean([per[q][(st, K)] for q in ids if (st, K) in per[q]])) for st in names if any((st, K) in per[q] for q in ids)}
            for b in ("star", "ecd", "fixed", "vhd"):
                pair = [(per[q][("lhd", K)], per[q][(b, K)]) for q in ids if (b, K) in per[q]]
                if not pair: continue
                d = np.array([x - y for x, y in pair]); boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
                row[f"lhd-{b}"] = [float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
            out["by_split"][f"{K}|{tt}"] = row
            print(f"K={K:3d} {tt:20s} n={len(ids):4d} " + " ".join(f"{st}={row[st]:.3f}" for st in names if st in row) + " | " +
                  " ".join(f"{k} {v[0]:+.3f}[{v[1]:+.3f},{v[2]:+.3f}]" for k, v in row.items() if k.startswith("lhd-")))
    for K in (50,):
        byc = defaultdict(lambda: defaultdict(list))
        for q in per:
            c = cls(recs[q])
            for st in names:
                if (st, K) in per[q]: byc[c][st].append(per[q][(st, K)])
        for c in sorted(byc):
            out["by_class"][f"{K}|{c}"] = {st: float(np.mean(v)) for st, v in byc[c].items()} | {"n": len(byc[c]["lhd"])}
            print(f"class {c:16s} n={len(byc[c]['lhd']):4d} " + " ".join(f"{st}={np.mean(v):.3f}" for st, v in byc[c].items()))
    # hedge width vs structure statistics
    byn = defaultdict(list); bya = defaultdict(list)
    for q, t in temps.items():
        if np.isnan(t): continue
        byn[min(len(recs[q]["seed_ids"]), 3)].append(t); bya[min(int(feats[q]["qfeats"][3]), 3)].append(t)
    out["temp"] = {"by_n_seed": {k: [float(np.mean(v)), len(v)] for k, v in sorted(byn.items())}, "by_ambiguity": {k: [float(np.mean(v)), len(v)] for k, v in sorted(bya.items())},
                   "per_question": temps}
    print("mean temperature by n_seed", {k: round(v[0], 3) for k, v in out["temp"]["by_n_seed"].items()}, "| by ambiguity", {k: round(v[0], 3) for k, v in out["temp"]["by_ambiguity"].items()})
    if args.metrics: json.dump(out, open(args.metrics, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("train")
    a.add_argument("--feats", required=True); a.add_argument("--val-feats", required=True); a.add_argument("--val-pkl", required=True); a.add_argument("--val-scores", required=True)
    a.add_argument("--out", required=True); a.add_argument("--objective", choices=["recall", "triple", "label"], default="recall"); a.add_argument("--no-temp", action="store_true")
    a.add_argument("--structured", action="store_true", help="logit = -a(q) cost + b(q) log prior + residual (starts at ECD-like weights)")
    a.add_argument("--beta", type=float, default=0.1, help="temperature of the triple-listwise surrogate (relative to max gain)")
    a.add_argument("--hard-only", action="store_true", help="drop training questions already fully covered at K=50 under uniform weights")
    a.add_argument("--train-pkls", default=""); a.add_argument("--train-scores", default="")
    a.add_argument("--eps", type=float, default=0.0, help="hypothesis inclusion threshold relative to max weight (0 = include all)")
    a.add_argument("--train-ks", nargs="+", type=int, default=[25, 50, 100], help="budgets used in the soft-recall objective (per-budget training: one K)")
    a.add_argument("--drop-feats", nargs="*", type=int, default=[], help="hypothesis feature indices to zero out (ablation), e.g. 19 20 21 22 23 = ranker features")
    a.add_argument("--epochs", type=int, default=12); a.add_argument("--lr", type=float, default=1e-3); a.add_argument("--hid", type=int, default=64)
    a.add_argument("--accum", type=int, default=8); a.add_argument("--seed", type=int, default=0); a.add_argument("--max-train", type=int, default=0); a.add_argument("--select-k", type=int, default=50)
    b = sub.add_parser("select")
    b.add_argument("--feats", required=True); b.add_argument("--pkl", required=True); b.add_argument("--scores", required=True); b.add_argument("--ckpt", required=True)
    b.add_argument("--out", required=True); b.add_argument("--ref-sel", default=None); b.add_argument("--ref-vhd", default=None); b.add_argument("--metrics", default=None)
    b.add_argument("--fixed-cfg", default=None, help='JSON {K: "kk|m|tau"}: fixed-weight special case in the same hypothesis space (chosen on hard-val)')
    args = ap.parse_args()
    train(args) if args.cmd == "train" else select(args)
