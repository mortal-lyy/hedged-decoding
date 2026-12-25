"""SubgraphRAG-style triple retriever (MLP + DDE) reimplemented for GTSQA records, plus training/inference.

python retriever.py train --train train.pkl --val val.pkl --emb-dir EMB --out ckpt.pt --labels gold|sp
python retriever.py infer --pkl test.pkl --emb-dir EMB --ckpt ckpt.pt --out scores_test.pkl
"""
import argparse, json, os, pickle, random, time
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing


class PEConv(MessagePassing):
    def __init__(self):
        super().__init__(aggr="mean")

    def forward(self, edge_index, x):
        return self.propagate(edge_index, x=x)

    def message(self, x_j):
        return x_j


class Retriever(nn.Module):
    def __init__(self, emb_size, num_rounds=2, num_reverse_rounds=2, hidden=None):
        super().__init__()
        self.layers = nn.ModuleList([PEConv() for _ in range(num_rounds)])
        self.rev_layers = nn.ModuleList([PEConv() for _ in range(num_reverse_rounds)])
        pe_dim = 2 + 2 * (num_rounds + num_reverse_rounds)
        in_size = 4 * emb_size + 2 * pe_dim
        hidden = hidden or emb_size
        self.pred = nn.Sequential(nn.Linear(in_size, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def node_feats(self, ent_emb, topic_onehot, edge_index):
        feats = [ent_emb, topic_onehot]
        h = topic_onehot
        for l in self.layers:
            h = l(edge_index, h); feats.append(h)
        h = topic_onehot
        rev = edge_index.flip(0)
        for l in self.rev_layers:
            h = l(rev, h); feats.append(h)
        return torch.cat(feats, 1)

    def forward(self, h_id, r_id, t_id, q_emb, ent_emb, rel_emb, topic_onehot):
        edge_index = torch.stack([h_id, t_id], 0)
        x = self.node_feats(ent_emb, topic_onehot, edge_index)
        feat = torch.cat([q_emb.expand(len(h_id), -1), x[h_id], rel_emb[r_id], x[t_id]], 1)
        return self.pred(feat).squeeze(-1)


class OfficialSubgraphRAG(nn.Module):
    """Wraps the official SubgraphRAG Retriever class (imported verbatim from the downloaded repo)."""
    def __init__(self, emb_size):
        super().__init__()
        import importlib.util, os, sys
        p = r"D:\scsa_work\repos\SubgraphRAG-main\retrieve\src\model\retriever.py"
        spec = importlib.util.spec_from_file_location("sgr_official_retriever", p); mod = importlib.util.module_from_spec(spec)
        sys.modules["sgr_official_retriever"] = mod; spec.loader.exec_module(mod)
        self.inner = mod.Retriever(emb_size, topic_pe=True, DDE_kwargs={"num_rounds": 2, "num_reverse_rounds": 2})

    def forward(self, h_id, r_id, t_id, q_emb, ent_emb, rel_emb, topic_onehot):
        return self.inner(h_id, r_id, t_id, q_emb, ent_emb, 0, rel_emb, topic_onehot).squeeze(-1)


class EmbCache:
    def __init__(self, emb_dir):
        self.labels = json.load(open(os.path.join(emb_dir, "labels.json"), encoding="utf-8"))
        self.index = {s: i for i, s in enumerate(self.labels)}
        self.emb = np.load(os.path.join(emb_dir, "emb.npy"), mmap_mode="r")
        self.questions = json.load(open(os.path.join(emb_dir, "questions.json"), encoding="utf-8"))
        self.qindex = {s: i for i, s in enumerate(self.questions)}
        self.q_emb = np.load(os.path.join(emb_dir, "q_emb.npy"))
        self.dim = self.emb.shape[1]

    def lookup(self, labels):
        idx = np.array([self.index.get(s, -1) for s in labels], dtype=np.int64)
        out = np.zeros((len(labels), self.dim), dtype=np.float32)
        ok = idx >= 0
        if ok.any():
            out[ok] = np.asarray(self.emb[idx[ok]]).astype(np.float32)
        return torch.from_numpy(out)

    def question(self, q):
        return torch.from_numpy(self.q_emb[self.qindex[q]].astype(np.float32)).unsqueeze(0)


def to_tensors(rec, cache, device):
    h = torch.from_numpy(rec["h"].astype(np.int64)).to(device)
    r = torch.from_numpy(rec["r"].astype(np.int64)).to(device)
    t = torch.from_numpy(rec["t"].astype(np.int64)).to(device)
    ent = cache.lookup(rec["ent_labels"]).to(device)
    rel = cache.lookup(rec["rel_labels"]).to(device)
    q = cache.question(rec["question"]).to(device)
    topic = torch.zeros(len(rec["ent_labels"]), dtype=torch.long)
    topic[rec["seed_ids"]] = 1
    topic = F.one_hot(topic, 2).float().to(device)
    return h, r, t, q, ent, rel, topic


def recall_at(scores, mask, ks):
    out = {}
    order = torch.argsort(scores, descending=True)
    rank = torch.empty_like(order); rank[order] = torch.arange(len(order), device=order.device)
    tgt = torch.from_numpy(mask).to(order.device).nonzero().squeeze(-1)
    if len(tgt) == 0:
        return None
    for k in ks:
        out[k] = (rank[tgt] < k).float().mean().item()
    return out


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    cache = EmbCache(args.emb_dir)
    train_files = args.train.split(",")
    val_recs = [r for r in pickle.load(open(args.val, "rb")) if r["gold_mask"].sum() > 0 and r["seed_ids"]]

    def iter_train():
        """stream training records shard by shard (one pkl in memory at a time)"""
        files = list(train_files); random.shuffle(files)
        for f in files:
            recs = [r for r in pickle.load(open(f, "rb")) if r[args.labels + "_mask"].sum() > 0 and r["seed_ids"]]
            hn = pickle.load(open(args.hardneg_dir + "/hn_" + os.path.basename(f), "rb")) if args.hardneg_dir else {}
            ch = pickle.load(open(args.chain_dir + "/chains_" + os.path.basename(f), "rb")) if args.chain_dir else {}
            random.shuffle(recs)
            for r in recs:
                r["_hn"] = hn.get(r["id"]); r["_chains"] = ch.get(r["id"])
                yield r
            del recs

    def chain_loss(logits, chains):
        """path-level loss: reference chains vs decoder-mined competing chains, cost(P) = sum_{e in P} -log sigmoid(logit_e)
        (optionally length-normalised). listwise: -log sum_ref exp(-C/tau) / sum_all exp(-C/tau); margin: hinge on min ref cost."""
        if not chains or not chains["neg"]:
            return None
        ls = F.logsigmoid(logits)
        def cost(ch):
            c = -ls[torch.as_tensor(ch, dtype=torch.long, device=logits.device)].sum()
            return c / len(ch) if args.chain_norm == "len" else c
        cr = torch.stack([cost(c) for c in chains["ref"]]); cn = torch.stack([cost(c) for c in chains["neg"]])
        if args.chain_loss == "listwise":
            allc = torch.cat([cr, cn])
            return -(torch.logsumexp(-cr / args.chain_tau, 0) - torch.logsumexp(-allc / args.chain_tau, 0))
        return F.relu(args.chain_margin + cr.min() - cn).mean()

    n_train = 0
    for f in train_files:
        n_train += sum(1 for r in pickle.load(open(f, "rb")) if r[args.labels + "_mask"].sum() > 0 and r["seed_ids"])
    if args.max_train:
        n_train = min(n_train, args.max_train)
    print(f"train {n_train} (from {len(train_files)} files) val {len(val_recs)} labels={args.labels} arch={args.arch}", flush=True)
    model = (OfficialSubgraphRAG(cache.dim) if args.arch == "official" else Retriever(cache.dim)).to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu")["state"]); print("initialized from", args.init)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best, patience = -1, 0
    for epoch in range(args.epochs):
        model.train(); tot = 0.0; t0 = time.time(); seen = 0; tot_chain = 0.0; n_chain = 0
        for rec in iter_train():
            if args.max_train and seen >= args.max_train:
                break
            h, r, t, q, ent, rel, topic = to_tensors(rec, cache, device)
            logits = model(h, r, t, q, ent, rel, topic)
            y = torch.from_numpy(rec[args.labels + "_mask"].astype(np.float32)).to(device)
            if args.hardneg_dir and rec.get("_hn") is not None:
                # decoder-aware structured training: up-weight hard negatives mined from the decoder's own confusions,
                # and up-weight positives so that gold paths outrank competing paths (path-margin surrogate).
                w = torch.ones_like(y); w[torch.from_numpy(rec["_hn"]).to(device)] = args.hardneg_weight; w[y > 0] = args.pos_weight
                loss = F.binary_cross_entropy_with_logits(logits, y, weight=w)
            else:
                loss = F.binary_cross_entropy_with_logits(logits, y)
            if args.chain_dir:
                cl = chain_loss(logits, rec.get("_chains"))
                if cl is not None:
                    loss = loss + args.chain_weight * cl; tot_chain += cl.item(); n_chain += 1
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); seen += 1
        model.eval(); rec_k = defaultdict(list); star_r = []
        with torch.no_grad():
            for rec in val_recs:
                h, r, t, q, ent, rel, topic = to_tensors(rec, cache, device)
                s = model(h, r, t, q, ent, rel, topic)
                rk = recall_at(s, rec["gold_mask"], [25, 50, 100, 200])
                if rk:
                    for k, v in rk.items():
                        rec_k[k].append(v)
                if args.val_metric in ("star", "star50"):
                    from assemble import steiner_star, fill, evaluate
                    sp = torch.sigmoid(s).cpu().numpy().astype(np.float32)
                    kv = 50 if args.val_metric == "star50" else 100
                    order = steiner_star(rec["h"], rec["t"], sp, rec["seed_ids"], [2] * len(rec["seed_ids"]), len(rec["ent_labels"]), 3)
                    star_r.append(evaluate(rec, fill(order, sp, kv), kv)["recall"])
        val = {k: float(np.mean(v)) for k, v in rec_k.items()}
        crit = float(np.mean(star_r)) if args.val_metric in ("star", "star50") else val[100]
        print(f"epoch {epoch} loss {tot/max(seen,1):.4f} chain {tot_chain/max(n_chain,1):.4f} val gold recall {val} star@{50 if args.val_metric == 'star50' else 100} {np.mean(star_r) if star_r else float('nan'):.4f} {time.time()-t0:.0f}s", flush=True)
        if crit > best:
            best, patience = crit, 0
            torch.save({"state": model.state_dict(), "dim": cache.dim, "labels": args.labels, "val": val, "arch": args.arch, "crit": crit}, args.out)
        else:
            patience += 1
            if patience >= args.patience:
                break
    print("best val gold recall@100", best)


def infer(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = EmbCache(args.emb_dir)
    ck = torch.load(args.ckpt, map_location="cpu")
    model = (OfficialSubgraphRAG(ck["dim"]) if ck.get("arch") == "official" else Retriever(ck["dim"])).to(device); model.load_state_dict(ck["state"]); model.eval()
    recs = pickle.load(open(args.pkl, "rb"))
    out = {}
    with torch.no_grad():
        for rec in recs:
            if len(rec["h"]) == 0:
                out[rec["id"]] = np.zeros(0, dtype=np.float32); continue
            h, r, t, q, ent, rel, topic = to_tensors(rec, cache, device)
            s = torch.sigmoid(model(h, r, t, q, ent, rel, topic)).cpu().numpy().astype(np.float32)
            out[rec["id"]] = s
    pickle.dump(out, open(args.out, "wb"), protocol=4)
    print("saved scores for", len(out), "questions ->", args.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("train")
    a.add_argument("--train", required=True); a.add_argument("--val", required=True)
    a.add_argument("--emb-dir", required=True); a.add_argument("--out", required=True)
    a.add_argument("--labels", choices=["gold", "sp"], default="gold")
    a.add_argument("--lr", type=float, default=1e-3); a.add_argument("--epochs", type=int, default=30)
    a.add_argument("--patience", type=int, default=5); a.add_argument("--seed", type=int, default=42)
    a.add_argument("--max-train", type=int, default=0)
    a.add_argument("--arch", choices=["ours", "official"], default="ours")
    a.add_argument("--init", default=None, help="initialize from an existing checkpoint (fine-tuning)")
    a.add_argument("--hardneg-dir", default=None); a.add_argument("--hardneg-weight", type=float, default=5.0); a.add_argument("--pos-weight", type=float, default=3.0)
    a.add_argument("--val-metric", choices=["topk", "star", "star50"], default="topk", help="checkpoint selection criterion: top-K recall@100, or hedged star decoder recall@100 / @50")
    a.add_argument("--chain-dir", default=None, help="directory with chains_<shard>.pkl from pathtrain_chains.py (enables the path-level loss)")
    a.add_argument("--chain-weight", type=float, default=1.0); a.add_argument("--chain-loss", choices=["listwise", "margin"], default="listwise")
    a.add_argument("--chain-tau", type=float, default=1.0); a.add_argument("--chain-margin", type=float, default=0.5)
    a.add_argument("--chain-norm", choices=["none", "len"], default="none", help="path cost = sum of edge costs (decoder-faithful) or mean per edge")
    b = sub.add_parser("infer")
    b.add_argument("--pkl", required=True); b.add_argument("--emb-dir", required=True)
    b.add_argument("--ckpt", required=True); b.add_argument("--out", required=True)
    args = ap.parse_args()
    train(args) if args.cmd == "train" else infer(args)
