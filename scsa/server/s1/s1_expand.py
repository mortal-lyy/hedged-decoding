# -*- coding: utf-8 -*-
"""S1 step 1: expand each question's candidate graph inside the REAL processed WikiKG2 graph.

The local scale test (p14_synth.py) reached 1e5-1e6 edges by tiling a question's own candidate graph,
so its distractors were duplicates of the evidence and only the implementation was being measured.
Here the distractors are real neighbourhoods: starting from the question's seed entities we walk the
actual 15.2M-edge graph in breadth-first order until the edge budget is reached, then union the result
with the published candidate graph so that gold_mask / sp_mask stay exact and recall remains meaningful.

Output records use the same keys as data/proc/test.pkl, so every downstream step is the existing one:
  embed_cache.py -> retriever.py infer -> lhd_build.py -> lhd_train.py select

python s1_expand.py --kg $KG --pkl $P/test.pkl --target 1000000 --n 200 \
    --out $SCSA_WORK/data/proc/s1_tier1e6.pkl
"""
import argparse, json, os, pickle, re, time
import numpy as np

QID = re.compile(r"\((Q\d+)\)\s*$")
PID = re.compile(r"\((P\d+)\)\s*$")


def tag(s):
    m = QID.search(s) or PID.search(s)
    return m.group(1) if m else None


class KG:
    """CSR view of the processed WikiKG2 graph, both directions."""

    def __init__(self, path):
        t0 = time.time()
        e = np.load(os.path.join(path, "edge_ids.npy"))
        self.rel = np.load(os.path.join(path, "relation_types.npy")).astype(np.int32)
        self.src = e[0].astype(np.int32)
        self.dst = e[1].astype(np.int32)
        self.n = int(max(self.src.max(), self.dst.max())) + 1
        self.node_labels = np.load(os.path.join(path, "node_labels.npy"), allow_pickle=True)
        self.node_ids = np.load(os.path.join(path, "node_ids.npy"), allow_pickle=True)
        self.rel_labels = np.load(os.path.join(path, "relation_labels.npy"), allow_pickle=True)
        self.rel_ids = np.load(os.path.join(path, "relation_ids.npy"), allow_pickle=True)
        # undirected CSR over edge indices: each edge appears under both endpoints
        both = np.concatenate([self.src, self.dst])
        eidx = np.concatenate([np.arange(len(self.src), dtype=np.int64)] * 2)
        order = np.argsort(both, kind="stable")
        self.adj_e = eidx[order].astype(np.int32)
        counts = np.bincount(both, minlength=self.n)
        self.indptr = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(counts, out=self.indptr[1:])
        del both, eidx, order, counts
        self.qid2node = {str(q): i for i, q in enumerate(self.node_ids)}
        print(f"KG loaded: {self.n} nodes, {len(self.src)} edges, {len(self.rel_labels)} relations "
              f"in {time.time() - t0:.0f}s", flush=True)

    def incident(self, v):
        return self.adj_e[self.indptr[v]:self.indptr[v + 1]]

    def expand(self, seeds, budget, rng):
        """BFS from seeds, collecting incident edges until `budget` distinct edges are held."""
        seen_e = set()
        visited = set(seeds)
        frontier = list(seeds)
        while frontier and len(seen_e) < budget:
            nxt = []
            # shuffle so a single very high degree hub does not consume the whole budget first
            rng.shuffle(frontier)
            for v in frontier:
                inc = self.incident(v)
                if len(inc) > budget:
                    inc = inc[:budget]
                for e in inc:
                    seen_e.add(int(e))
                    if len(seen_e) >= budget:
                        break
                if len(seen_e) >= budget:
                    break
                for e in inc:
                    for w in (int(self.src[e]), int(self.dst[e])):
                        if w not in visited:
                            visited.add(w)
                            nxt.append(w)
            frontier = nxt
        return np.fromiter(seen_e, dtype=np.int64, count=len(seen_e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", required=True)
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--target", type=int, required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    kg = KG(args.kg)
    recs = pickle.load(open(args.pkl, "rb"))

    picked, out = 0, []
    t0 = time.time()
    stats = {"edges": [], "unmapped_seeds": 0, "skipped": 0}
    for r in recs:
        if picked >= args.n:
            break
        if r.get("gold_mask") is None or not np.asarray(r["gold_mask"]).any() or not r.get("seed_ids"):
            continue
        ents = r["ent_labels"]
        seed_qids = [tag(ents[i]) for i in r["seed_ids"]]
        seeds = [kg.qid2node[q] for q in seed_qids if q and q in kg.qid2node]
        if not seeds:
            stats["unmapped_seeds"] += 1
            continue

        # distractor edges from the real graph
        extra = kg.expand(seeds, args.target, rng)
        if len(extra) < args.target * 0.5:
            stats["skipped"] += 1          # neighbourhood too small to reach this tier
            continue

        # ---- merge: published candidate graph first (keeps triple order, so the masks stay valid) ----
        ent_l = list(ents)
        rel_l = list(r["rel_labels"])
        ent_pos = {s: i for i, s in enumerate(ent_l)}
        rel_pos = {s: i for i, s in enumerate(rel_l)}
        h = [np.asarray(r["h"], dtype=np.int32)]
        rr = [np.asarray(r["r"], dtype=np.int32)]
        t = [np.asarray(r["t"], dtype=np.int32)]
        n_orig = len(r["h"])

        # triples already present must not be added twice
        have = set(zip(np.asarray(r["h"]).tolist(), np.asarray(r["r"]).tolist(), np.asarray(r["t"]).tolist()))

        eh, er, et = [], [], []
        for e in extra:
            s_i, d_i, rel_i = int(kg.src[e]), int(kg.dst[e]), int(kg.rel[e])
            sl = f"{kg.node_labels[s_i]} ({kg.node_ids[s_i]})"
            dl = f"{kg.node_labels[d_i]} ({kg.node_ids[d_i]})"
            rl = f"{kg.rel_labels[rel_i]} ({kg.rel_ids[rel_i]})"
            a = ent_pos.get(sl)
            if a is None:
                a = ent_pos[sl] = len(ent_l); ent_l.append(sl)
            b = ent_pos.get(dl)
            if b is None:
                b = ent_pos[dl] = len(ent_l); ent_l.append(dl)
            c = rel_pos.get(rl)
            if c is None:
                c = rel_pos[rl] = len(rel_l); rel_l.append(rl)
            if (a, c, b) in have:
                continue
            eh.append(a); er.append(c); et.append(b)

        if eh:
            h.append(np.asarray(eh, dtype=np.int32))
            rr.append(np.asarray(er, dtype=np.int32))
            t.append(np.asarray(et, dtype=np.int32))
        h = np.concatenate(h); rr = np.concatenate(rr); t = np.concatenate(t)

        gm = np.zeros(len(h), dtype=bool); gm[:n_orig] = np.asarray(r["gold_mask"], dtype=bool)
        sm = np.zeros(len(h), dtype=bool)
        if r.get("sp_mask") is not None:
            sm[:n_orig] = np.asarray(r["sp_mask"], dtype=bool)

        rec = dict(r)
        rec.update(ent_labels=ent_l, rel_labels=rel_l, h=h, r=rr, t=t,
                   gold_mask=gm, sp_mask=sm, n_orig_triples=n_orig, s1_target=args.target)
        out.append(rec)
        stats["edges"].append(len(h))
        picked += 1
        if picked % 10 == 0:
            print(f"{picked}/{args.n} questions, last E={len(h)}, {time.time() - t0:.0f}s", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(out, f, protocol=4)
    e = np.asarray(stats["edges"])
    print(f"saved {len(out)} records -> {args.out}")
    print(f"edges/question mean {e.mean():.0f} min {e.min()} max {e.max()}  "
          f"unmapped_seeds {stats['unmapped_seeds']} too_small {stats['skipped']}  "
          f"{time.time() - t0:.0f}s  size {os.path.getsize(args.out) / 2**30:.2f} GB")


if __name__ == "__main__":
    main()
