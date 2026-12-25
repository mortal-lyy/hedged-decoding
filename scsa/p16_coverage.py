# -*- coding: utf-8 -*-
"""S2.1: four-layer coverage decomposition on GTSQA, CWQ and WebQSP (lhdL, K=50).

Layers per question with gold:
  L0 answer in candidate graph      any triple endpoint equals an answer entity
  L1 answer in hypothesis set       any hypothesis triple endpoint equals an answer entity
  L2 answer selected at K=50        the selection contains a triple touching the answer
  L3 full recall                    every reference triple is selected
Miss categories: graph_miss (L0 fails), struct_miss (L0 ok, L1 fails), select_miss (L1 ok, L2 fails),
partial (L2 ok, L3 fails), full.

python p16_coverage.py
"""
import json, os, pickle
import numpy as np

ROOT = r"D:\scsa_work\runs"
L = os.path.join(ROOT, "lhd")
PROC = r"D:\scsa_work\data\proc"
K = 50

DS = {
    "GTSQA": dict(pkl=os.path.join(PROC, "test.pkl"), feats=os.path.join(L, "featsU_test_s42.pkl"),
                  sel=os.path.join(L, "sel_lhdLretr_s42.pkl")),
    "CWQ": dict(pkl=os.path.join(PROC, "cwq_test.pkl"), feats=os.path.join(L, "featsU_cwq_test_s42.pkl"),
                sel=os.path.join(L, "sel_lhdL_cwq_s42.pkl")),
    "WebQSP": dict(pkl=os.path.join(PROC, "webqsp_test.pkl"), feats=os.path.join(L, "featsU_webqsp_test_s42.pkl"),
                   sel=os.path.join(L, "sel_lhdL_webqsp_s42.pkl")),
}


def sel_key(d):
    k0 = next(iter(d.values()))
    if ("lhd", K) in k0:
        return ("lhd", K)
    return [k for k in k0 if isinstance(k, tuple) and k[1] == K][0]


def main():
    out = {}
    for name, cfg in DS.items():
        print(f"== {name}", flush=True)
        recs = {r["id"]: r for r in pickle.load(open(cfg["pkl"], "rb"))}
        feats = pickle.load(open(cfg["feats"], "rb"))
        sels = pickle.load(open(cfg["sel"], "rb"))
        key = sel_key(sels)
        cnt = dict(n=0, L0=0, L1=0, L2=0, L3=0, gold_triple_in_hyp=0)
        miss = dict(graph=0, struct=0, select=0, partial=0, full=0)
        by_type = {}
        for qid, q in feats.items():
            if qid not in recs:
                continue
            r = recs[qid]
            gold = set(int(a) for a in r.get("answer_ids", []))
            ng = len(gold)
            if not gold or ng == 0:
                continue
            cnt["n"] += 1
            gl = np.fromiter(gold, dtype=np.int64)
            h = np.asarray(r["h"]); t = np.asarray(r["t"])
            in_graph = bool(np.isin(h, gl).any() or np.isin(t, gl).any())
            hyps = q.get("hyps") or []
            tids = sorted({int(x) for hy in hyps for x in hy["tids"]})
            in_hyp = False
            if tids:
                ta = np.asarray(tids, dtype=np.int64)
                in_hyp = bool(np.isin(h[ta], gl).any() or np.isin(t[ta], gl).any())
            gmask = r.get("gold_mask")
            gold_tids = set(int(i) for i in np.where(gmask)[0]) if gmask is not None else set()
            g_in_hyp = bool(gold_tids & set(tids))
            sel = [int(i) for i in sels[qid][key]] if qid in sels else []
            in_sel = False
            if sel:
                sa = np.asarray(sel, dtype=np.int64)
                in_sel = bool(np.isin(h[sa], gl).any() or np.isin(t[sa], gl).any())
            full = (sum(1 for i in sel if i in gold_tids) == ng) if gold_tids else False
            cnt["L0"] += in_graph; cnt["L1"] += in_hyp; cnt["L2"] += in_sel; cnt["L3"] += full
            cnt["gold_triple_in_hyp"] += g_in_hyp
            if not in_graph: miss["graph"] += 1
            elif not in_hyp: miss["struct"] += 1
            elif not in_sel: miss["select"] += 1
            elif not full: miss["partial"] += 1
            else: miss["full"] += 1
            tt = r.get("test_type", ["ALL"])
            for x in list(tt) + ["ALL"]:
                b = by_type.setdefault(x, dict(n=0, L0=0, L1=0, L2=0, L3=0))
                b["n"] += 1; b["L0"] += in_graph; b["L1"] += in_hyp; b["L2"] += in_sel; b["L3"] += full
        n = max(1, cnt["n"])
        row = dict(n=cnt["n"], L0=cnt["L0"] / n, L1=cnt["L1"] / n, L2=cnt["L2"] / n, L3=cnt["L3"] / n,
                   gold_triple_in_hyp=cnt["gold_triple_in_hyp"] / n,
                   miss={k: v / n for k, v in miss.items()},
                   miss_n=miss, by_type={k: {kk: (vv / max(1, b["n"])) if kk != "n" else vv for kk, vv in b.items()}
                                         for k, b in by_type.items()})
        out[name] = row
        print(f"  n={cnt['n']} in_graph={row['L0']:.3f} in_hyp={row['L1']:.3f} in_sel={row['L2']:.3f} full={row['L3']:.3f}")
        print(f"  miss: " + " ".join(f"{k}={v/n:.3f}" for k, v in miss.items()), flush=True)
    p = os.path.join(ROOT, "ext", "p16_coverage.json")
    json.dump(out, open(p, "w"), indent=1)
    print("saved", p)


if __name__ == "__main__":
    main()
