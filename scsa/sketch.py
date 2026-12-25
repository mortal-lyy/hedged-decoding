"""Sketch predictor: predicts, for each seed entity, its hop-depth to the answer (1..5) and a join flag, from
question embedding + seed embedding. Relation-agnostic by construction.

python sketch.py train --train train.pkl --val val.pkl --emb-dir EMB --out sketch.pt
python sketch.py predict --pkl test.pkl --emb-dir EMB --ckpt sketch.pt --out sketch_test.pkl
"""
import argparse, pickle, random
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from retriever import EmbCache

MAX_D = 5


class SketchNet(nn.Module):
    def __init__(self, dim, hidden=512):
        super().__init__()
        self.depth = nn.Sequential(nn.Linear(3 * dim, hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden, MAX_D))
        self.join = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, q, seeds):
        qq = q.expand(len(seeds), -1)
        d = self.depth(torch.cat([qq, seeds, qq * seeds], 1))
        j = self.join(q).squeeze(-1)
        return d, j


def examples(recs):
    for r in recs:
        depths = r["sketch"]["seed_depths"]
        if not r["seed_ids"] or any(d < 1 or d > MAX_D for d in depths):
            continue
        yield r


def batch(rec, cache, device):
    q = cache.question(rec["question"]).to(device)
    seeds = cache.lookup([rec["ent_labels"][i] for i in rec["seed_ids"]]).to(device)
    return q, seeds


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(0); torch.manual_seed(0)
    cache = EmbCache(args.emb_dir)
    tr = list(examples(pickle.load(open(args.train, "rb"))))
    va = list(examples(pickle.load(open(args.val, "rb"))))
    print("train", len(tr), "val", len(va), "depth dist", Counter(d for r in tr for d in r["sketch"]["seed_depths"]))
    model = SketchNet(cache.dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    cnt = Counter(d for r in tr for d in r["sketch"]["seed_depths"])
    if args.class_weight:
        w = torch.tensor([1.0 / max(cnt.get(d, 1), 1) for d in range(1, MAX_D + 1)], device=device)
        w = w / w.sum() * MAX_D
    else:
        w = None
    best = -1
    for ep in range(args.epochs):
        model.train(); random.shuffle(tr)
        for r in tr:
            q, s = batch(r, cache, device)
            d, j = model(q, s)
            yd = torch.tensor([x - 1 for x in r["sketch"]["seed_depths"]], device=device)
            yj = torch.tensor([float(r["sketch"]["join"])], device=device)
            loss = F.cross_entropy(d, yd, weight=w) + 0.3 * F.binary_cross_entropy_with_logits(j, yj)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval(); cd = cj = nd = nj = 0; exact = 0
        with torch.no_grad():
            for r in va:
                q, s = batch(r, cache, device)
                d, j = model(q, s)
                pd = (d.argmax(1) + 1).tolist()
                cd += sum(int(a == b) for a, b in zip(pd, r["sketch"]["seed_depths"])); nd += len(pd)
                exact += int(pd == r["sketch"]["seed_depths"])
                cj += int((j.item() > 0) == r["sketch"]["join"]); nj += 1
        acc_d, acc_j, acc_q = cd / max(nd, 1), cj / max(nj, 1), exact / max(len(va), 1)
        print(f"epoch {ep} seed-depth acc {acc_d:.3f} question-exact {acc_q:.3f} join acc {acc_j:.3f}", flush=True)
        if acc_q > best:
            best = acc_q; torch.save({"state": model.state_dict(), "dim": cache.dim}, args.out)
    print("best question-exact", best)


def predict(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = EmbCache(args.emb_dir)
    ck = torch.load(args.ckpt, map_location="cpu")
    model = SketchNet(ck["dim"]).to(device); model.load_state_dict(ck["state"]); model.eval()
    out = {}
    with torch.no_grad():
        for r in pickle.load(open(args.pkl, "rb")):
            if not r["seed_ids"]:
                out[r["id"]] = dict(seed_depths=[], conf=[], join=False); continue
            q, s = batch(r, cache, device)
            d, j = model(q, s)
            p = F.softmax(d, 1)
            out[r["id"]] = dict(seed_depths=(p.argmax(1) + 1).tolist(), conf=p.max(1).values.tolist(),
                                join=bool(j.item() > 0), probs=p.cpu().numpy())
    pickle.dump(out, open(args.out, "wb"))
    print("saved", len(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("train"); a.add_argument("--train", required=True); a.add_argument("--val", required=True)
    a.add_argument("--emb-dir", required=True); a.add_argument("--out", required=True); a.add_argument("--epochs", type=int, default=15)
    a.add_argument("--class-weight", action="store_true")
    b = sub.add_parser("predict"); b.add_argument("--pkl", required=True); b.add_argument("--emb-dir", required=True)
    b.add_argument("--ckpt", required=True); b.add_argument("--out", required=True)
    args = ap.parse_args()
    train(args) if args.cmd == "train" else predict(args)
