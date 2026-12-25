"""GNN-RAG-style baseline on GTSQA candidate graphs (faithful re-implementation of the retrieval mechanism):
1) a node-level GNN seeded at topic entities, with relation-text messages, trained to score answer nodes;
2) retrieval = union of shortest paths (undirected BFS) from each seed to the top-m predicted answer nodes;
   optional fill to budget K with the triple scorer's top-K.

python gnnrag_baseline.py train --train train.pkl --val val.pkl --emb-dir EMB --out gnn.pt
python gnnrag_baseline.py infer --pkl test.pkl --emb-dir EMB --ckpt gnn.pt --scores scores_gold_s42.pkl --ks 25 50 100 --top-m 5 --out sel_gnnrag.pkl
"""
import argparse, pickle, random, time
from collections import defaultdict, deque
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from retriever import EmbCache


class RelMP(MessagePassing):
    def __init__(self, dim, hid):
        super().__init__(aggr="add")
        self.msg = nn.Sequential(nn.Linear(hid + dim + dim, hid), nn.ReLU(), nn.Linear(hid, hid))
        self.upd = nn.GRUCell(hid, hid)

    def forward(self, x, edge_index, rel_e, q):
        m = self.propagate(edge_index, x=x, rel_e=rel_e, q=q.expand(rel_e.size(0), -1))
        return self.upd(m, x)

    def message(self, x_j, rel_e, q):
        return self.msg(torch.cat([x_j, rel_e, q], 1))


class GatedMP(MessagePassing):
    """NSM/ReaRev-style: message = neighbor state gated by relation-question match; mean aggregation; LayerNorm."""
    def __init__(self, dim, hid):
        super().__init__(aggr="mean")
        self.gate = nn.Sequential(nn.Linear(2 * dim, hid), nn.ReLU(), nn.Linear(hid, hid))
        self.lin = nn.Linear(hid, hid); self.norm = nn.LayerNorm(hid)

    def forward(self, x, edge_index, rel_e, q):
        m = self.propagate(edge_index, x=x, rel_e=rel_e, q=q.expand(rel_e.size(0), -1))
        return self.norm(torch.relu(self.lin(m)) + x)

    def message(self, x_j, rel_e, q):
        return x_j * torch.sigmoid(self.gate(torch.cat([rel_e, q], 1)))


class AnswerGNNStable(nn.Module):
    def __init__(self, dim, hid=256, layers=3):
        super().__init__()
        self.seed = nn.Parameter(torch.randn(hid) * 0.1)
        self.layers = nn.ModuleList([GatedMP(dim, hid) for _ in range(layers)])
        self.out = nn.Sequential(nn.Linear(hid + dim, hid), nn.ReLU(), nn.Linear(hid, 1))

    def forward(self, h_id, r_id, t_id, q, ent, rel, topic):
        x = topic[:, 1:2] * self.seed.unsqueeze(0)  # only seeds carry initial mass
        ei = torch.cat([torch.stack([h_id, t_id]), torch.stack([t_id, h_id])], 1)
        re = torch.cat([rel[r_id], rel[r_id]], 0)
        for l in self.layers:
            x = l(x, ei, re, q)
        return self.out(torch.cat([x, ent], 1)).squeeze(-1)


class AnswerGNN(nn.Module):
    def __init__(self, dim, hid=256, layers=3):
        super().__init__()
        self.init = nn.Linear(2 + dim, hid)  # topic one-hot + entity text emb
        self.layers = nn.ModuleList([RelMP(dim, hid) for _ in range(layers)])
        self.out = nn.Sequential(nn.Linear(hid + dim, hid), nn.ReLU(), nn.Linear(hid, 1))

    def forward(self, h_id, r_id, t_id, q, ent, rel, topic):
        x = torch.relu(self.init(torch.cat([topic, ent], 1)))
        # bidirectional edges
        ei = torch.cat([torch.stack([h_id, t_id]), torch.stack([t_id, h_id])], 1)
        re = torch.cat([rel[r_id], rel[r_id]], 0)
        for l in self.layers:
            x = l(x, ei, re, q)
        return self.out(torch.cat([x, q.expand(x.size(0), -1)], 1)).squeeze(-1)


def tensors(rec, cache, device):
    h = torch.from_numpy(rec["h"].astype(np.int64)).to(device)
    r = torch.from_numpy(rec["r"].astype(np.int64)).to(device)
    t = torch.from_numpy(rec["t"].astype(np.int64)).to(device)
    ent = cache.lookup(rec["ent_labels"]).to(device); rel = cache.lookup(rec["rel_labels"]).to(device)
    q = cache.question(rec["question"]).to(device)
    topic = torch.zeros(len(rec["ent_labels"]), dtype=torch.long); topic[rec["seed_ids"]] = 1
    return h, r, t, q, ent, rel, F.one_hot(topic, 2).float().to(device)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed); torch.manual_seed(args.seed)
    cache = EmbCache(args.emb_dir)
    tr = [x for x in pickle.load(open(args.train, "rb")) if x["answer_ids"] and x["seed_ids"]]
    va = [x for x in pickle.load(open(args.val, "rb")) if x["answer_ids"] and x["seed_ids"]]
    model = (AnswerGNNStable if args.variant == "stable" else AnswerGNN)(cache.dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best = -1
    for ep in range(args.epochs):
        model.train(); random.shuffle(tr); tot = 0; t0 = time.time()
        for rec in tr:
            h, r, t, q, ent, rel, topic = tensors(rec, cache, device)
            logits = model(h, r, t, q, ent, rel, topic)
            target = torch.zeros(len(logits), device=device); target[rec["answer_ids"]] = 1.0 / len(rec["answer_ids"])
            loss = -(target * F.log_softmax(logits, 0)).sum()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tot += loss.item()
        model.eval(); hits = defaultdict(list)
        with torch.no_grad():
            for rec in va:
                h, r, t, q, ent, rel, topic = tensors(rec, cache, device)
                top = torch.topk(model(h, r, t, q, ent, rel, topic), 20).indices.tolist()
                for m in (1, 5, 10, 20):
                    hits[m].append(float(any(a in top[:m] for a in rec["answer_ids"])))
        v = {m: float(np.mean(x)) for m, x in hits.items()}
        print(f"epoch {ep} loss {tot/len(tr):.3f} val answer-hit@1/5/10/20 {v[1]:.3f}/{v[5]:.3f}/{v[10]:.3f}/{v[20]:.3f} {time.time()-t0:.0f}s", flush=True)
        if v[5] > best:
            best = v[5]; torch.save({"state": model.state_dict(), "dim": cache.dim, "variant": args.variant}, args.out)
    print("best val hit@5", best)


def bfs_paths(adj, src, dst):
    """triples on all shortest undirected paths src->dst (bounded)"""
    dist = {src: 0}; par = defaultdict(list); dq = deque([src]); found = None
    while dq:
        u = dq.popleft()
        if found is not None and dist[u] >= found:
            break
        for v, tid in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1; dq.append(v); par[v].append((u, tid))
            elif dist[v] == dist[u] + 1:
                par[v].append((u, tid))
            if v == dst and found is None:
                found = dist[v]
    if dst not in dist:
        return set()
    out, stack, seen = set(), [dst], set()
    while stack:
        x = stack.pop()
        if x == src or x in seen:
            continue
        seen.add(x)
        for u, tid in par[x][:5]:
            out.add(tid); stack.append(u)
    return out


def infer(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = EmbCache(args.emb_dir); ck = torch.load(args.ckpt, map_location="cpu")
    model = (AnswerGNNStable if ck.get("variant") == "stable" else AnswerGNN)(ck["dim"]).to(device); model.load_state_dict(ck["state"]); model.eval()
    recs = pickle.load(open(args.pkl, "rb")); scores = pickle.load(open(args.scores, "rb")) if args.scores else {}
    sels, cand_hit = {}, defaultdict(list)
    with torch.no_grad():
        for rec in recs:
            if not rec["seed_ids"] or len(rec["h"]) == 0:
                continue
            h, r, t, q, ent, rel, topic = tensors(rec, cache, device)
            node_scores = model(h, r, t, q, ent, rel, topic).cpu().numpy()
            order = np.argsort(-node_scores)
            cands = [int(v) for v in order if int(v) not in set(rec["seed_ids"])][: args.top_m]
            for m in (5, 10, 20):
                cand_hit[m].append(float(any(a in [int(v) for v in order[:m]] for a in rec["answer_ids"])))
            adj = defaultdict(list)
            for i in range(len(rec["h"])):
                adj[rec["h"][i]].append((rec["t"][i], i)); adj[rec["t"][i]].append((rec["h"][i], i))
            chosen, seen = [], set()
            for a in cands:
                for s in rec["seed_ids"]:
                    for tid in sorted(bfs_paths(adj, s, a)):
                        if tid not in seen:
                            seen.add(tid); chosen.append(int(tid))
            sels[rec["id"]] = {}
            sc = scores.get(rec["id"])
            for k in args.ks:
                sels[rec["id"]][("gnnrag", k)] = chosen[:k]
                if sc is not None:
                    fill = list(chosen[:k]); st = set(fill)
                    for i in np.argsort(-sc):
                        if len(fill) >= k:
                            break
                        if int(i) not in st:
                            fill.append(int(i)); st.add(int(i))
                    sels[rec["id"]][("gnnrag_fill", k)] = fill
    pickle.dump(sels, open(args.out, "wb"), protocol=4)
    print("GNN answer candidate hit@5/10/20 on test:", {m: round(float(np.mean(v)), 3) for m, v in cand_hit.items()})
    # evaluate
    from assemble import evaluate
    agg = defaultdict(lambda: defaultdict(list))
    for rec in recs:
        if rec["id"] not in sels or rec["gold_mask"].sum() == 0:
            continue
        for (name, k), sel in sels[rec["id"]].items():
            m = evaluate(rec, sel, k)
            for tt in list(rec["test_type"]) + ["ALL"]:
                for mk, mv in m.items():
                    if mv is not None:
                        agg[(name, k, tt)][mk].append(mv)
    for tt in ["ALL", "in_distribution", "unseen_relation_type", "unseen_graph_type"]:
        print("==", tt)
        for k in args.ks:
            for name in ("gnnrag", "gnnrag_fill"):
                d = agg.get((name, k, tt))
                if d:
                    print(f"{name:12s} K={k:4d} recall {np.mean(d['recall']):.3f} prec {np.mean(d['precision']):.3f} ansR {np.mean(d['ans_recall']):.3f} n_sel {np.mean(d['n']):.1f} n={len(d['recall'])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("train"); a.add_argument("--train", required=True); a.add_argument("--val", required=True)
    a.add_argument("--emb-dir", required=True); a.add_argument("--out", required=True); a.add_argument("--epochs", type=int, default=6); a.add_argument("--seed", type=int, default=42)
    a.add_argument("--variant", choices=["basic", "stable"], default="stable"); a.add_argument("--lr", type=float, default=1e-3)
    b = sub.add_parser("infer"); b.add_argument("--pkl", required=True); b.add_argument("--emb-dir", required=True); b.add_argument("--ckpt", required=True)
    b.add_argument("--scores", default=None); b.add_argument("--ks", nargs="+", type=int, default=[25, 50, 100]); b.add_argument("--top-m", type=int, default=5); b.add_argument("--out", required=True)
    args = ap.parse_args()
    train(args) if args.cmd == "train" else infer(args)
