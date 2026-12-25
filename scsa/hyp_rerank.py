"""Hypothesis reranker for HHR: score (structure z, answer a) hypotheses with path-level features, then select triples by
expected coverage under the learned hypothesis weights.

python hyp_rerank.py build  --pkl rr_train.pkl --scores scores_rr_train.pkl --emb-dir EMB --out feats_rr_train.pkl
python hyp_rerank.py train  --feats feats_rr_train.pkl --val-feats feats_val.pkl --out rerank.pt
python hyp_rerank.py select --feats feats_test.pkl --pkl test.pkl --ckpt rerank.pt --ks 25 50 100 --out sel_hhr.pkl
"""
import argparse, pickle, random, time
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from assemble import bounded_dijkstra, path_triples, top_joint_sketches, evaluate, EPS
from retriever import EmbCache

PRIOR = [0.74, 0.22, 0.035, 0.004, 0.001]
N_FEAT = 16


def build_hyps(rec, s, cache, k_sketch=5, top_m=20):
    """Return list of hypotheses: dict(z, a, triples:set, feats:np.array, label:int)."""
    h, t, n = rec["h"], rec["t"], len(rec["ent_labels"]); seeds = rec["seed_ids"]; seed_set = set(seeds)
    w = -np.log(s + EPS)
    adj = [[] for _ in range(n)]
    deg = np.zeros(n)
    for i in range(len(h)):
        adj[h[i]].append((t[i], i, w[i])); adj[t[i]].append((h[i], i, w[i])); deg[h[i]] += 1; deg[t[i]] += 1
    q = cache.question(rec["question"]).numpy()[0]
    ent = cache.lookup(rec["ent_labels"]).numpy(); rel = cache.lookup(rec["rel_labels"]).numpy()
    ent_sim = ent @ q; rel_sim = rel @ q
    combos = top_joint_sketches(np.array([PRIOR] * len(seeds)), k_sketch)
    hyps = []; appear = defaultdict(int)
    per_z = []
    for depths, pz in combos:
        reach, parents = [], []
        for sd, d in zip(seeds, depths):
            oc, par = bounded_dijkstra(adj, sd, d, n); reach.append(oc); parents.append(par)
        cand = defaultdict(lambda: [0.0, 0])
        for oc in reach:
            for v, (c, d) in oc.items():
                if v not in seed_set:
                    cand[v][0] += c; cand[v][1] += 1
        ranked = sorted(cand.items(), key=lambda kv: (-(kv[1][1] >= len(seeds)), -kv[1][1], kv[1][0]))[:top_m]
        per_z.append((depths, pz, ranked, reach, parents))
        for v, _ in ranked:
            appear[v] += 1
    ans = set(rec["answer_ids"])
    for depths, pz, ranked, reach, parents in per_z:
        for rank, (v, (cost, cover)) in enumerate(ranked):
            tr = set(); costs = []
            for oc, par in zip(reach, parents):
                if v in oc:
                    tr.update(path_triples(par, v, oc[v][1])); costs.append(oc[v][0])
            if not tr:
                continue
            tr_l = list(tr)
            tsc = s[tr_l]
            feats = np.array([
                pz, cover / len(seeds), float(np.sum(costs)), float(np.mean(costs)), float(np.max(costs)), float(np.min(costs)),
                float(sum(depths)), float(len(tr_l)), np.log1p(deg[v]), float(ent_sim[v]),
                float(np.mean(rel_sim[rec["r"][tr_l]])), float(tsc.max()), float(tsc.min()), float(tsc.mean()),
                float(rank) / top_m, appear[v] / len(combos),
            ], dtype=np.float32)
            hyps.append(dict(z=tuple(depths), a=int(v), triples=tr, feats=feats, label=int(v in ans)))
    return hyps


class Reranker(nn.Module):
    def __init__(self, d=N_FEAT, hid=64, feat_idx=None):
        super().__init__()
        self.feat_idx = list(feat_idx) if feat_idx is not None else list(range(d))
        self.net = nn.Sequential(nn.Linear(len(self.feat_idx), hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, 1))

    def forward(self, x):
        if x.shape[1] != len(self.feat_idx):
            x = x[:, self.feat_idx]
        return self.net(x).squeeze(-1)


def build(args):
    cache = EmbCache(args.emb_dir)
    recs = pickle.load(open(args.pkl, "rb")); scores = pickle.load(open(args.scores, "rb"))
    out = {}; t0 = time.time()
    for i, rec in enumerate(recs):
        s = scores.get(rec["id"])
        if s is None or len(s) == 0 or not rec["seed_ids"]:
            continue
        out[rec["id"]] = build_hyps(rec, s, cache, args.k_sketch, args.top_m)
        if i % 200 == 0:
            print(i, f"{time.time()-t0:.0f}s", flush=True)
    pickle.dump(out, open(args.out, "wb"), protocol=4)
    npos = sum(any(h["label"] for h in v) for v in out.values())
    print("questions", len(out), "with a correct hypothesis", npos, f"({npos/len(out):.3f}) mean hyps", np.mean([len(v) for v in out.values()]))


def listwise_loss(logits, labels):
    if labels.sum() == 0:
        return None
    target = labels / labels.sum()
    return -(target * F.log_softmax(logits, 0)).sum()


# feature groups for ablation (indices into the 16-dim feature vector)
FEATURE_GROUPS = {
    "all": list(range(N_FEAT)),
    "no_prior": [i for i in range(N_FEAT) if i not in (0, 6)],            # structure prior, depth sum
    "no_pathcost": [i for i in range(N_FEAT) if i not in (2, 3, 4, 5)],   # path cost statistics
    "no_text": [i for i in range(N_FEAT) if i not in (9, 10)],            # candidate / relation text similarity to question
    "no_triplescore": [i for i in range(N_FEAT) if i not in (11, 12, 13)],
    "no_structural": [i for i in range(N_FEAT) if i not in (1, 7, 8, 14, 15)],  # coverage, path length, degree, rank, cross-structure frequency
    "pathcost_only": [1, 2, 3, 4, 5],
}


def cand_recall(feats_q, weights=None, ms=(5, 10, 20)):
    """rank unique candidate nodes by max weight (or by original order if None)"""
    node_w = {}
    ws = weights if weights is not None else [-(i) for i in range(len(feats_q))]
    for hyp, wgt in zip(feats_q, ws):
        a = hyp["a"]
        if a not in node_w or wgt > node_w[a]:
            node_w[a] = wgt
    ranked = [a for a, _ in sorted(node_w.items(), key=lambda kv: -kv[1])]
    correct = {h["a"] for h in feats_q if h["label"]}
    return {m: float(any(a in correct for a in ranked[:m])) for m in ms}


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(0); torch.manual_seed(0)
    tr = pickle.load(open(args.feats, "rb")); va = pickle.load(open(args.val_feats, "rb"))
    allf = np.concatenate([h["feats"] for v in tr.values() for h in v]); mu, sd = allf.mean(0), allf.std(0) + 1e-6
    feat_idx = FEATURE_GROUPS[args.feature_group]
    model = Reranker(feat_idx=feat_idx).to(device); opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    keys = list(tr.keys()); best = -1
    for ep in range(args.epochs):
        model.train(); random.shuffle(keys); tot = 0; nb = 0
        for k in keys:
            hy = tr[k]
            x = torch.from_numpy((np.stack([h["feats"] for h in hy]) - mu) / sd).to(device)
            y = torch.tensor([h["label"] for h in hy], dtype=torch.float32, device=device)
            loss = listwise_loss(model(x), y)
            if loss is None:
                continue
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); nb += 1
        model.eval(); rec = defaultdict(list); base = defaultdict(list)
        with torch.no_grad():
            for k, hy in va.items():
                x = torch.from_numpy((np.stack([h["feats"] for h in hy]) - mu) / sd).to(device)
                wgt = model(x).cpu().numpy().tolist()
                for m, v in cand_recall(hy, wgt).items():
                    rec[m].append(v)
                for m, v in cand_recall(hy, [-h["feats"][2] - 1000 * (1 - h["feats"][1]) for h in hy]).items():
                    base[m].append(v)
        r = {m: round(float(np.mean(v)), 3) for m, v in rec.items()}; b = {m: round(float(np.mean(v)), 3) for m, v in base.items()}
        print(f"epoch {ep} loss {tot/max(nb,1):.3f} val cand-recall reranked {r} | path-cost baseline {b}", flush=True)
        if r[5] > best:
            best = r[5]; torch.save({"state": model.state_dict(), "mu": mu, "sd": sd, "feat_idx": feat_idx}, args.out)
    print("best val cand-recall@5", best, "feature_group", args.feature_group)


def select(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False); mu, sd = ck["mu"], ck["sd"]
    model = Reranker(feat_idx=ck.get("feat_idx")).to(device); model.load_state_dict(ck["state"]); model.eval()
    feats = pickle.load(open(args.feats, "rb")); recs = {r["id"]: r for r in pickle.load(open(args.pkl, "rb"))}
    scores = pickle.load(open(args.scores, "rb")) if args.scores else {}
    sels = {}; cr = defaultdict(list); crb = defaultdict(list)
    with torch.no_grad():
        for qid, hy in feats.items():
            x = torch.from_numpy((np.stack([h["feats"] for h in hy]) - mu) / sd).to(device)
            logits = model(x).cpu().numpy()
            for m, v in cand_recall(hy, logits.tolist()).items():
                cr[m].append(v)
            for m, v in cand_recall(hy, [-h["feats"][2] - 1000 * (1 - h["feats"][1]) for h in hy]).items():
                crb[m].append(v)
            wts = np.exp((logits - logits.max()) / args.tau); wts /= wts.sum()
            # expected-coverage greedy (additive): gain(t) = sum_h w_h / |T_h|
            gain = defaultdict(float)
            for hyp, wgt in zip(hy, wts):
                for tid in hyp["triples"]:
                    gain[tid] += wgt / len(hyp["triples"])
            order = [tid for tid, _ in sorted(gain.items(), key=lambda kv: -kv[1])]
            sc = scores.get(qid)
            sels[qid] = {}
            for k in args.ks:
                sel = order[:k]
                if sc is not None and len(sel) < k:
                    st = set(sel)
                    for i in np.argsort(-sc):
                        if len(sel) >= k:
                            break
                        if int(i) not in st:
                            sel.append(int(i)); st.add(int(i))
                sels[qid][("hhr", k)] = sel
                # hypothesis-path verbalization under the same triple budget: emit top-weighted hypotheses as path lines
                rec = recs[qid]
                ID_RE = __import__("re").compile(r"\s*\((?:Q|P)\d+\)\s*$")
                cl = lambda s: ID_RE.sub("", s).strip()
                lines, covered = [], set()
                for hi in np.argsort(-wts):
                    hyp = hy[hi]
                    if len(covered | hyp["triples"]) > k:
                        continue
                    covered |= hyp["triples"]
                    # build path text per seed: follow triples from seed to a
                    tr = list(hyp["triples"]); a = hyp["a"]
                    adj = defaultdict(list)
                    for i in tr:
                        adj[int(rec["h"][i])].append((int(rec["t"][i]), i, True)); adj[int(rec["t"][i])].append((int(rec["h"][i]), i, False))
                    for s_ in rec["seed_ids"]:
                        # BFS within hypothesis triples
                        prev = {int(s_): None}; dq = [int(s_)]; qi = 0
                        while qi < len(dq):
                            u = dq[qi]; qi += 1
                            for v, i, fwd in adj[u]:
                                if v not in prev:
                                    prev[v] = (u, i, fwd); dq.append(v)
                        if a not in prev:
                            continue
                        segs = []; x = a
                        while prev[x] is not None:
                            u, i, fwd = prev[x]
                            segs.append((u, i, fwd, x)); x = u
                        text = cl(rec["ent_labels"][int(s_)])
                        for u, i, fwd, v in reversed(segs):
                            rl = cl(rec["rel_labels"][rec["r"][i]])
                            text += (f" --{rl}--> " if fwd else f" <--{rl}-- ") + cl(rec["ent_labels"][v])
                        if text not in lines:
                            lines.append(text)
                    if len(covered) >= k:
                        break
                sels[qid][("hhr_paths", k)] = lines
    pickle.dump(sels, open(args.out, "wb"), protocol=4)
    print("test candidate recall reranked", {m: round(float(np.mean(v)), 3) for m, v in cr.items()}, "| path-cost", {m: round(float(np.mean(v)), 3) for m, v in crb.items()})
    agg = defaultdict(lambda: defaultdict(list))
    for qid, d in sels.items():
        rec = recs[qid]
        if rec["gold_mask"].sum() == 0:
            continue
        for (name, k), sel in d.items():
            if name != "hhr":
                continue
            m = evaluate(rec, sel, k)
            for tt in list(rec["test_type"]) + ["ALL"]:
                for mk, mv in m.items():
                    if mv is not None:
                        agg[(k, tt)][mk].append(mv)
    for tt in ["ALL", "in_distribution", "unseen_relation_type", "unseen_graph_type"]:
        print("==", tt)
        for k in args.ks:
            d = agg[(k, tt)]
            print(f"hhr K={k:4d} recall {np.mean(d['recall']):.3f} prec {np.mean(d['precision']):.3f} ansR {np.mean(d['ans_recall']):.3f} n={len(d['recall'])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("build"); a.add_argument("--pkl", required=True); a.add_argument("--scores", required=True); a.add_argument("--emb-dir", required=True)
    a.add_argument("--out", required=True); a.add_argument("--k-sketch", type=int, default=5); a.add_argument("--top-m", type=int, default=20)
    b = sub.add_parser("train"); b.add_argument("--feats", required=True); b.add_argument("--val-feats", required=True); b.add_argument("--out", required=True); b.add_argument("--epochs", type=int, default=30)
    b.add_argument("--feature-group", choices=list(FEATURE_GROUPS.keys()), default="all")
    c = sub.add_parser("select"); c.add_argument("--feats", required=True); c.add_argument("--pkl", required=True); c.add_argument("--ckpt", required=True)
    c.add_argument("--scores", default=None); c.add_argument("--ks", nargs="+", type=int, default=[25, 50, 100]); c.add_argument("--tau", type=float, default=1.0); c.add_argument("--out", required=True)
    args = ap.parse_args()
    {"build": build, "train": train, "select": select}[args.cmd](args)
