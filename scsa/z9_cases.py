# -*- coding: utf-8 -*-
"""V3.5: qualitative cases.

Picks three representative questions from the full GTSQA test set:
  1 hedge_success    multi-seed question where lhd recall@50 is high and top-k is low
  2 allocation_fail  gold present in the hypothesis set but the current selection misses it (taxonomy C)
  3 easy_case        single-seed, depth-1 question where top-k already works (shows lhd does no harm)

Prints question, seed/answer entities, selected triples, and the attached reader verdict.

python z9_cases.py --reader D:\...\readerD_lhdU_50_s42.json
"""
import argparse, json, pickle
from collections import defaultdict
import numpy as np
import torch

from assemble import fill
from lhd_train import LHD, include_mask

L = r"D:\scsa_work\runs\lhd"
R = r"D:\scsa_work\runs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", default=r"D:\scsa_work\data\proc\test.pkl")
    ap.add_argument("--feats", default=rf"{L}\featsU_test_s42.pkl")
    ap.add_argument("--scores", default=rf"{R}\scores_full_gte_test_s42.pkl")
    ap.add_argument("--ckpt", default=rf"{L}\lhdU_s42.pt")
    ap.add_argument("--reader", default=rf"{R}\readerD_lhdU_50_s42.json")
    ap.add_argument("--taxonomy", default=rf"{R}\ext\p13_failure_lhdU_s42.json")
    ap.add_argument("--out", default=rf"{R}\ext\z9_cases.json")
    args = ap.parse_args()
    recs = {r["id"]: r for r in pickle.load(open(args.pkl, "rb"))}
    feats = pickle.load(open(args.feats, "rb")); scores = pickle.load(open(args.scores, "rb"))
    reader = json.load(open(args.reader)); tax = json.load(open(args.taxonomy))["perq"]
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = LHD(len(ck["mu"]), len(ck["qmu"]), ck["hid"], ck["use_temp"], ck.get("structured", False))
    model.load_state_dict(ck["state"]); model.eval()
    mu, sd, qmu, qsd = [torch.from_numpy(ck[k]) for k in ("mu", "sd", "qmu", "qsd")]
    eps = float(ck.get("eps", 0.0))
    K = 50

    def triple_text(r, e):
        return f"{r['ent_labels'][int(r['h'][e])]} --{r['rel_labels'][int(r['r'][e])]}--> {r['ent_labels'][int(r['t'][e])]}"

    cases = {}
    picked = set()
    with torch.no_grad():
        for qid, q in feats.items():
            if str(qid) not in tax or qid not in scores or not q["hyps"]: continue
            r = recs[qid]; s = scores[qid]; gold = set(int(t) for t in q["gold"]); ng = len(gold)
            if ng == 0: continue
            n_seed = int(q["qfeats"][0])
            X = torch.from_numpy(np.stack([h["feats"] for h in q["hyps"]])); qf = torch.from_numpy(np.asarray(q["qfeats"], dtype=np.float32))
            w, _, _ = model((X - mu) / sd, (qf - qmu) / qsd, X)
            m = include_mask(w, eps); wn = (w * m).numpy(); wn = wn / wn.sum() if wn.sum() > 0 else w.numpy()
            g = defaultdict(float)
            for hi, h in enumerate(q["hyps"]):
                for t in h["tids"]: g[t] += wn[hi] / len(h["tids"])
            order = [int(t) for t, _ in sorted(g.items(), key=lambda kv: -kv[1])]
            sel = fill(order, s, K); sel_set = set(sel)
            topk = set(int(i) for i in np.argsort(-s)[:K])
            lr = len(sel_set & gold) / ng; tr = len(topk & gold) / ng
            cat = tax[str(qid)]["cat"]
            em = reader.get(str(qid), {}).get("em")
            info = None
            if "hedge" not in cases and n_seed >= 3 and lr >= 0.999 and tr <= 0.5 and qid not in picked:
                info = "hedge_success"
            elif "alloc" not in cases and cat == "C_allocation" and qid not in picked:
                info = "allocation_fail"
            elif "easy" not in cases and n_seed == 1 and tr >= 0.999 and lr >= 0.999 and qid not in picked:
                info = "easy_case"
            if not info: continue
            picked.add(qid)
            common = sel_set & topk
            only_lhd = [e for e in sel if e in gold and e not in common]
            only_topk = [e for e in topk if e in gold and e not in common]
            cases[info] = dict(
                qid=int(qid), question=r["question"], n_seed=n_seed, test_type=r["test_type"],
                seeds=[r["ent_labels"][int(v)] for v in r["seed_ids"]],
                answers=[r["ent_labels"][int(v)] for v in r["answer_ids"]],
                gold_recall_lhd=lr, gold_recall_topk=tr, reader_em=em,
                lhd_gold_not_in_topk=[triple_text(r, e) for e in only_lhd][:4],
                topk_gold_not_in_lhd=[triple_text(r, e) for e in only_topk][:4],
                sample_lhd=[triple_text(r, e) for e in sel[:6]],
                sample_topk=[triple_text(r, e) for e in sorted(topk)[:6]],
            )
            if len(cases) == 3: break
    json.dump(cases, open(args.out, "w"), indent=1, ensure_ascii=False)
    for name, c in cases.items():
        print(f"\n### {name}  qid={c['qid']}  n_seed={c['n_seed']}  test={c['test_type']}")
        print("Q:", c["question"])
        print("seeds:", c["seeds"], "| answers:", c["answers"])
        print(f"gold recall: lhd={c['gold_recall_lhd']:.2f} topk={c['gold_recall_topk']:.2f} | reader_em={c['reader_em']}")
        if c["lhd_gold_not_in_topk"]: print(" lhd-only gold:", c["lhd_gold_not_in_topk"])
        if c["topk_gold_not_in_lhd"]: print(" topk-only gold:", c["topk_gold_not_in_lhd"])
        print(" lhd sample:", c["sample_lhd"][:3])
    print("\nsaved", args.out)


if __name__ == "__main__":
    main()
