"""Item 9: decoder-aware hard-negative mining for the triple scorer.
For each training question, run the hedged decoder (uniform depth-2 star, m=3) on the current scorer's scores and collect
selected non-gold triples (decoder confusions) as hard negatives. Saves per-shard masks (same order as records) that
retriever.py can use as extra negative weight.

python mine_hardneg.py --pkl shard.pkl --scores scores_shard.pkl --out hn_shard.pkl --m 3 --depth 2 --budget 60
"""
import argparse, pickle, time
import numpy as np
from assemble import steiner_star, fill


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--scores", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--m", type=int, default=3); ap.add_argument("--depth", type=int, default=2); ap.add_argument("--budget", type=int, default=60)
    args = ap.parse_args()
    recs = pickle.load(open(args.pkl, "rb")); scores = pickle.load(open(args.scores, "rb"))
    out = {}; t0 = time.time(); stats = []
    for rec in recs:
        s = scores.get(rec["id"])
        if s is None or len(s) == 0 or not rec["seed_ids"] or rec["gold_mask"].sum() == 0:
            continue
        order = steiner_star(rec["h"], rec["t"], s, rec["seed_ids"], [args.depth] * len(rec["seed_ids"]), len(rec["ent_labels"]), args.m)
        sel = fill(order, s, args.budget)
        hn = np.zeros(len(s), dtype=bool)
        for i in sel:
            if not rec["gold_mask"][i]:
                hn[i] = True
        out[rec["id"]] = hn; stats.append(int(hn.sum()))
    pickle.dump(out, open(args.out, "wb"), protocol=4)
    print(f"mined hard negatives for {len(out)} questions, mean {np.mean(stats):.1f} per question, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
