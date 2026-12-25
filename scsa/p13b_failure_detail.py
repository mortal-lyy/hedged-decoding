# -*- coding: utf-8 -*-
"""S6: refined failure taxonomy at K=50 with reader outputs.

Same categories as p13, but each coverage failure is decomposed by where the gold edges live:
  E_coverage_none  -> E1 gold in no hypothesis at all (construction miss)
                      E2 gold in some hypothesis but not the selected/answered one (allocation at hyp level)
  D_coverage_partial -> missed gold edges: share inside any hypothesis, share inside top-K by base score
Also records the best base-score rank of a gold edge, so "reachable with larger K" vs "invisible to the scorer"
can be told apart. Emits 5 qualitative cases spanning categories with the reader's answer.

python p13b_failure_detail.py --feats ... --scores ... --ckpt ... --reader ... --pkl ... --out ...
"""
import argparse, json, pickle
from collections import Counter, defaultdict
import numpy as np
import torch

from assemble import fill
from lhd_train import LHD, include_mask

K = 50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True); ap.add_argument("--scores", required=True)
    ap.add_argument("--ckpt", required=True); ap.add_argument("--reader", required=True)
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--out", default=r"D:\scsa_work\runs\ext\p13b_failure_lhdL_s42.json")
    ap.add_argument("--n-cases", type=int, default=5)
    args = ap.parse_args()
    feats = pickle.load(open(args.feats, "rb")); scores = pickle.load(open(args.scores, "rb"))
    reader = json.load(open(args.reader, encoding="utf-8"))
    recs = {r["id"]: r for r in pickle.load(open(args.pkl, "rb"))}
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = LHD(len(ck["mu"]), len(ck["qmu"]), ck["hid"], ck["use_temp"], ck.get("structured", False))
    model.load_state_dict(ck["state"]); model.eval()
    mu, sd, qmu, qsd = [torch.from_numpy(ck[k]) for k in ("mu", "sd", "qmu", "qsd")]
    eps = float(ck.get("eps", 0.0))

    cats = Counter(); perq = {}
    with torch.no_grad():
        for qid, q in feats.items():
            if qid not in scores or not q["hyps"]:
                continue
            gold = set(int(t) for t in q["gold"]); ng = len(gold)
            if ng == 0:
                continue
            X = torch.from_numpy(np.stack([h["feats"] for h in q["hyps"]]))
            qf = torch.from_numpy(np.asarray(q["qfeats"], dtype=np.float32))
            w, _, _ = model((X - mu) / sd, (qf - qmu) / qsd, X)
            m = include_mask(w, eps); wn = (w * m).numpy()
            wn = wn / wn.sum() if wn.sum() > 0 else w.numpy()
            g = defaultdict(float)
            for hi, h in enumerate(q["hyps"]):
                for t in h["tids"]:
                    g[t] += wn[hi] / len(h["tids"])
            order = [int(t) for t, _ in sorted(g.items(), key=lambda kv: -kv[1])]
            cur = set(fill(order, scores[qid], K))
            lab = [i for i, h in enumerate(q["hyps"]) if h["label"] == 1]
            best = max(lab, key=lambda i: wn[i]) if lab else None
            best_t = set(int(t) for t in q["hyps"][best]["tids"]) if best is not None else set()
            orc = set(fill(q["hyps"][best]["tids"], scores[qid], K)) if best is not None else set()
            union_hyp = set(t for h in q["hyps"] for t in h["tids"])
            s = np.asarray(scores[qid], dtype=np.float64)
            sord = np.argsort(-s)
            rank_of = {int(e): int(r) for r, e in enumerate(sord)}
            gold_ranks = sorted(rank_of.get(t, 10 ** 9) for t in gold)
            c_rec = len(cur & gold) / ng; o_rec = len(orc & gold) / ng
            rv = reader.get(str(qid))
            em = bool(rv.get("em")) if isinstance(rv, dict) else None
            if em is None:
                cat = "A_sel_full" if c_rec >= 1.0 else ("C_allocation" if o_rec > c_rec else
                      ("D_coverage_partial" if o_rec > 0 else "E_coverage_none"))
            elif c_rec >= 1.0 and em:
                cat = "A_success"
            elif c_rec >= 1.0 and not em:
                cat = "B_reader_error"
            elif o_rec > c_rec:
                cat = "C_allocation"
            elif o_rec > 0:
                cat = "D_coverage_partial"
            else:
                cat = "E_coverage_none"
            cats[cat] += 1
            missed = gold - cur
            perq[str(qid)] = dict(
                cat=cat, n_gold=ng, c_rec=c_rec, o_rec=o_rec, em=em,
                gold_in_any_hyp=len(gold & union_hyp), gold_in_best_hyp=len(gold & best_t),
                missed_in_any_hyp=len(missed & union_hyp), n_missed=len(missed),
                missed_top50=sum(1 for t in missed if rank_of.get(t, 10 ** 9) < K),
                best_gold_rank=gold_ranks[0] if gold_ranks else 10 ** 9,
                ide_rank=gold_ranks[len(gold_ranks) // 2] if gold_ranks else 10 ** 9)
    n = sum(cats.values())

    # decompose E and D
    e_detail = dict(E1_no_hyp=0, E2_in_other_hyp=0, E_rank_le200=0, E_rank_le1000=0, E_rank_gt1000=0)
    d_rows = []
    for q in perq.values():
        if q["cat"] == "E_coverage_none":
            if q["gold_in_any_hyp"] == 0:
                e_detail["E1_no_hyp"] += 1
            else:
                e_detail["E2_in_other_hyp"] += 1
            r = q["best_gold_rank"]
            e_detail["E_rank_le200"] += int(r <= 200)
            e_detail["E_rank_le1000"] += int(r <= 1000)
            e_detail["E_rank_gt1000"] += int(r > 1000)
        if q["cat"] == "D_coverage_partial" and q["n_missed"]:
            d_rows.append(q["missed_in_any_hyp"] / q["n_missed"])
    out = dict(n=n, counts=dict(cats), shares={k: v / n for k, v in cats.items()},
               e_detail={k: dict(count=v, share=v / max(1, cats["E_coverage_none"]))
                         for k, v in e_detail.items()},
               d_missed_in_hyp=float(np.mean(d_rows)) if d_rows else None,
               e_best_rank=[q["best_gold_rank"] for q in perq.values() if q["cat"] == "E_coverage_none"])

    # qualitative cases: first question per requested category, capped
    want = ["E_coverage_none", "D_coverage_partial", "B_reader_error", "C_allocation", "A_success"]
    cases = []
    for cat in want:
        if len(cases) >= args.n_cases:
            break
        for qid, q in perq.items():
            if q["cat"] != cat:
                continue
            rid = int(qid); rec = recs.get(rid)
            if rec is None:
                continue
            rv = reader.get(qid, {})
            cases.append(dict(
                qid=rid, cat=cat, question=rec.get("question"), test_type=rec.get("test_type"),
                gold_answers=list(dict.fromkeys([rec["ent_labels"][a] for a in rec["answer_ids"]])),
                n_gold=q["n_gold"], c_rec=q["c_rec"], o_rec=q["o_rec"],
                reader_answer=rv.get("answer"), reader_em=rv.get("em"),
                gold_in_any_hyp=q["gold_in_any_hyp"], best_gold_rank=q["best_gold_rank"]))
            break
    out["cases"] = cases
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"n={n}")
    for k in sorted(cats):
        print(f"  {k:22s} {cats[k]:5d}  {cats[k]/n:6.1%}")
    print("E split:", {k: (v["count"], round(v["share"], 3)) for k, v in out["e_detail"].items()})
    print(f"D: missed gold edges inside any hypothesis: {out['d_missed_in_hyp']:.3f}")
    print("saved", args.out)


if __name__ == "__main__":
    main()
