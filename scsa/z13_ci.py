# -*- coding: utf-8 -*-
"""S1: unified statistical closeout of the paper's claims.

Recomputes per-question recall for the selection claims (3-seed averages), reads per-question
reader EM for the end-to-end claims, runs paired bootstrap over questions, and applies Holm
within pre-frozen families. Frozen claim list (fixed before computing):

  F1 selection, GTSQA: L>topk @25/50/100, U>topk @25/50/100, L>U @50   (3-seed mean)
  F2 selection, cross-dataset: CWQ L/U/B>topk @50, WebQSP L/B>topk @50
  F3 transfer @50: CWQ->GTSQA, GTSQA->CWQ, GTSQA->WebQSP, WebQSP->GTSQA vs target-trained
  F4 readers: D lhdL@50 vs topk@50 (GTSQA), D lhdL@25 vs topk@25, D vhdS@50 vs lhdL@50,
              D lhdU@50 vs topk@50, Qwen lhdL@50 vs topk, CWQ lhdL@50 vs topk, WebQSP lhdL@50 vs topk
  F5 mechanism: P_gold L vs U @50 with equal recall
  F6 reader interventions: from analysis.json (already bootstrapped)
  F7 descriptive (no CI): bound/proposition, submodular, budget value, robustness, latency, sensitivity

python z13_ci.py
"""
import glob, json, os, pickle
import numpy as np
import torch

from lhd_train import LHD, include_mask

ROOT = r"D:\scsa_work\runs"
L = os.path.join(ROOT, "lhd")
KS = (25, 50, 100)
RNG = np.random.default_rng(0)
OUT = os.path.join(ROOT, "ext", "claims_table.json")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_cf = {}; _cs = {}


def feats_of(name):
    p = os.path.join(L, name)
    if p not in _cf:
        _cf[p] = pickle.load(open(p, "rb"))
    return _cf[p]


def scores_of(name):
    p = os.path.join(ROOT, name)
    if p not in _cs:
        _cs[p] = pickle.load(open(p, "rb"))
    return _cs[p]


def build_items(feats, scores):
    items = {}
    for qid, q in feats.items():
        if qid not in scores: continue
        hy = q.get("hyps") or []
        gold = set(int(t) for t in (q.get("gold") or []))
        if not hy or not gold: continue
        X = np.stack([h["feats"] for h in hy]).astype(np.float32)
        qf = np.asarray(q["qfeats"], dtype=np.float32)
        tid_index, rows, cols, vals = {}, [], [], []
        gflag = []
        for j, h in enumerate(hy):
            tids = [int(t) for t in h["tids"]]
            gflag.append(any(t in gold for t in tids))
            n = len(tids)
            for t in tids:
                i = tid_index.setdefault(t, len(tid_index)); rows.append(i); cols.append(j); vals.append(1.0 / max(1, n))
        M = np.zeros((max(1, len(tid_index)), len(hy)), dtype=np.float32)
        if rows: M[rows, cols] = vals
        U = np.asarray(sorted(tid_index, key=tid_index.get), dtype=np.int64)
        items[qid] = (X, qf, M, U, np.asarray(gflag, dtype=bool), len(gold), gold)
    return items


@torch.no_grad()
def eval_cell(items, scores, ck):
    model = LHD(len(ck["mu"]), len(ck["qmu"]), ck["hid"], ck["use_temp"], ck.get("structured", False)).to(DEV)
    model.load_state_dict(ck["state"]); model.eval()
    mu, sd, qmu, qsd = [torch.from_numpy(ck[k]).to(DEV) for k in ("mu", "sd", "qmu", "qsd")]
    eps = float(ck.get("eps", 0.0)); drop = list(ck.get("drop_feats", []) or [])
    out = {}
    for qid, (X, qf, M, U, gflag, ng, gset) in items.items():
        if X.shape[1] != len(ck["mu"]) or qf.shape[0] != len(ck["qmu"]):
            return None
        Xt = torch.from_numpy(X.copy()).to(DEV)
        if drop: Xt[:, drop] = 0.0
        qt = torch.from_numpy(qf).to(DEV)
        w, _, _ = model((Xt - mu) / sd, (qt - qmu) / qsd, Xt)
        m = include_mask(w, eps)
        mass = (w * m).cpu().numpy()
        g = M @ mass
        keep = np.nonzero(g > 0)[0]
        order = [int(U[i]) for i in keep[np.argsort(-g[keep])]]
        s = scores[qid]
        rec = {}
        for K in KS:
            sel = order[:K]; seen = set(sel)
            if len(sel) < K:
                for i in np.argsort(-s):
                    if len(sel) >= K: break
                    if int(i) not in seen: sel.append(int(i)); seen.add(int(i))
            rec[K] = sum(1 for t in sel if t in gset) / ng
        pg = float(mass[gflag].sum() / max(1e-9, mass.sum()))
        out[qid] = dict(r=rec, pg=pg)
    return out


def topk_cell(items, scores):
    out = {}
    for qid, (X, qf, M, U, gflag, ng, gset) in items.items():
        s = scores[qid]; rec = {}
        for K in KS:
            sel = np.argsort(-s)[:K]
            rec[K] = sum(1 for t in sel if int(t) in gset) / ng
        out[qid] = dict(r=rec)
    return out


def ckpt(name):
    return torch.load(os.path.join(L, name), map_location="cpu", weights_only=False)


def avg(dicts, ids, key):
    out = []
    for i in ids:
        vals = [d[i]["r"].get(key) for d in dicts if i in d]
        vals = [v for v in vals if v is not None]
        out.append(float(np.mean(vals)) if vals else float("nan"))
    return np.array(out)


def common_ids(*dict_lists):
    s = set(dict_lists[0])
    for d in dict_lists[1:]:
        s &= set(d)
    return sorted(s)


def avg_pg(dicts, ids):
    return np.array([np.mean([d[i]["pg"] for d in dicts if i in d]) for i in ids])


def boot(a, b, n=4000):
    d = np.asarray(a) - np.asarray(b)
    if len(d) == 0: return dict(n=0, diff=float("nan"), lo=float("nan"), hi=float("nan"), p=1.0)
    bs = np.array([d[RNG.integers(0, len(d), len(d))].mean() for _ in range(n)])
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return dict(n=int(len(d)), diff=float(d.mean()), lo=float(np.percentile(bs, 2.5)),
                hi=float(np.percentile(bs, 97.5)), p=float(min(1.0, p)))


def holm(ps):
    m = len(ps); order = np.argsort(ps); adj = np.empty(m); run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[idx]))
        adj[idx] = run
    return adj


def reader_em(name):
    p = os.path.join(ROOT, name + ".json")
    if not os.path.exists(p): return None
    d = json.load(open(p, encoding="utf-8"))
    if not d or any(v.get("error") for v in d.values()): return None
    return {str(k): (1.0 if v["em"] else 0.0) for k, v in d.items()}


def reader_pair(names_a, names_b, keep=None):
    A = [reader_em(n) for n in names_a]; B = reader_em(names_b)
    A = [a for a in A if a]
    if not A or B is None: return None
    ids = sorted(set(B) & set(A[0]))
    if keep is not None: ids = [i for i in ids if int(i) in keep]
    if not ids: return None
    a = np.array([np.mean([x[i] for x in A]) for i in ids])
    b = np.array([B[i] for i in ids])
    return boot(a, b)


def gold_ids(pkl):
    recs = pickle.load(open(os.path.join(r"D:\scsa_work\data\proc", pkl), "rb"))
    return set(int(r["id"]) for r in recs if np.asarray(r.get("gold_mask", np.zeros(0))).sum() > 0)


def main():
    claims = {}
    print("== building items", flush=True)
    gts_feats = [feats_of(f"featsU_test_s{s}.pkl") for s in (42, 43, 44)]
    gts_scores = [scores_of(f"scores_full_gte_test_s{s}.pkl") for s in (42, 43, 44)]
    gts_items = [build_items(f, s) for f, s in zip(gts_feats, gts_scores)]
    print("  GTSQA items", [len(x) for x in gts_items], flush=True)

    print("== F1 GTSQA selection", flush=True)
    Lc = [eval_cell(it, sc, ckpt(f"lhdL_s{s}.pt")) for it, sc, s in zip(gts_items, gts_scores, (42, 43, 44))]
    Uc = [eval_cell(it, sc, ckpt(f"lhdU_s{s}.pt")) for it, sc, s in zip(gts_items, gts_scores, (42, 43, 44))]
    TK = [topk_cell(it, sc) for it, sc in zip(gts_items, gts_scores)]
    ids = common_ids(*Lc, *Uc, *TK)
    ids_f1 = ids
    F1 = {}
    for K in KS:
        F1[f"L>topk@{K}"] = boot(avg(Lc, ids, K), avg(TK, ids, K))
    for K in KS:
        F1[f"U>topk@{K}"] = boot(avg(Uc, ids, K), avg(TK, ids, K))
    F1["L>U@50"] = boot(avg(Lc, ids, 50), avg(Uc, ids, 50))
    adj = holm([F1[k]["p"] for k in F1])
    for k, a in zip(F1, adj): F1[k]["p_holm"] = float(a)
    claims["F1"] = F1
    for k, v in F1.items():
        print(f"  {k:12s} {v['diff']:+.4f} [{v['lo']:+.4f},{v['hi']:+.4f}] p={v['p']:.2g} holm={v['p_holm']:.2g}", flush=True)

    print("== F2 cross-dataset selection", flush=True)
    F2 = {}
    cwq_s = scores_of("scores_cwq_test_s42.pkl")
    cwq_pre = {fn: build_items(feats_of(fn), cwq_s)
               for fn in ("featsU_cwq_test_s42.pkl", "feats_cwq_test_s42.pkl")
               if os.path.exists(os.path.join(L, fn))}
    cwq_i = cwq_pre["featsU_cwq_test_s42.pkl"]
    cwq_tk = topk_cell(cwq_i, cwq_s)

    def pick(pre, ck):
        for fn, it in pre.items():
            q = next(iter(it.values()))
            if q[0].shape[1] == len(ck["mu"]) and q[1].shape[0] == len(ck["qmu"]):
                return it
        return None

    for tag in ("lhdL", "lhdU", "lhdB"):
        ck = ckpt(f"{tag}_cwq_s42.pt")
        c = eval_cell(pick(cwq_pre, ck), cwq_s, ck)
        ids = sorted(set(c) & set(cwq_tk))
        F2[f"CWQ {tag}>topk@50"] = boot(avg([c], ids, 50), avg([cwq_tk], ids, 50))
    wq_s = scores_of("scores_webqsp_test_s42.pkl")
    wq_pre = {fn: build_items(feats_of(fn), wq_s)
              for fn in ("featsU_webqsp_test_s42.pkl", "feats_webqsp_test_s42.pkl")
              if os.path.exists(os.path.join(L, fn))}
    wq_i = wq_pre["featsU_webqsp_test_s42.pkl"]
    wq_tk = topk_cell(wq_i, wq_s)
    for tag in ("lhdL", "lhdB"):
        ck = ckpt(f"{tag}_webqsp_s42.pt")
        c = eval_cell(pick(wq_pre, ck), wq_s, ck)
        ids = sorted(set(c) & set(wq_tk))
        F2[f"WebQSP {tag}>topk@50"] = boot(avg([c], ids, 50), avg([wq_tk], ids, 50))
    adj = holm([F2[k]["p"] for k in F2])
    for k, a in zip(F2, adj): F2[k]["p_holm"] = float(a)
    claims["F2"] = F2
    for k, v in F2.items():
        print(f"  {k:22s} {v['diff']:+.4f} [{v['lo']:+.4f},{v['hi']:+.4f}] p={v['p']:.2g} holm={v['p_holm']:.2g}", flush=True)

    print("== F3 transfer", flush=True)
    F3 = {}
    src_c = eval_cell(gts_items[0], gts_scores[0], ckpt("lhdL_cwq_s42.pt"))
    ids = sorted(set(src_c) & set(Lc[0]))
    F3["CWQ->GTSQA vs target"] = boot(avg([src_c], ids, 50), avg([Lc[0]], ids, 50))
    src_c = eval_cell(cwq_i, cwq_s, ckpt("lhdL_s42.pt"))
    tgt_c = eval_cell(cwq_i, cwq_s, ckpt("lhdL_cwq_s42.pt"))
    ids = sorted(set(src_c) & set(tgt_c))
    F3["GTSQA->CWQ vs target"] = boot(avg([src_c], ids, 50), avg([tgt_c], ids, 50))
    src_c = eval_cell(wq_i, wq_s, ckpt("lhdL_s42.pt"))
    tgt_c = eval_cell(wq_i, wq_s, ckpt("lhdL_webqsp_s42.pt"))
    ids = sorted(set(src_c) & set(tgt_c))
    F3["GTSQA->WebQSP vs target"] = boot(avg([src_c], ids, 50), avg([tgt_c], ids, 50))
    src_c = eval_cell(gts_items[0], gts_scores[0], ckpt("lhdL_webqsp_s42.pt"))
    ids = sorted(set(src_c) & set(Lc[0]))
    F3["WebQSP->GTSQA vs target"] = boot(avg([src_c], ids, 50), avg([Lc[0]], ids, 50))
    adj = holm([F3[k]["p"] for k in F3])
    for k, a in zip(F3, adj): F3[k]["p_holm"] = float(a)
    claims["F3"] = F3
    for k, v in F3.items():
        print(f"  {k:26s} {v['diff']:+.4f} [{v['lo']:+.4f},{v['hi']:+.4f}] p={v['p']:.2g} holm={v['p_holm']:.2g}", flush=True)

    print("== F4 readers", flush=True)
    F4 = {}
    gts_keep = gold_ids("test.pkl"); cwq_keep = gold_ids("cwq_test.pkl"); wq_keep = gold_ids("webqsp_test.pkl")
    F4["GTSQA L50>topk50"] = reader_pair([f"readerD_lhdL_50_s{s}" for s in (42, 43, 44)], "readerD_topk_50_r1", gts_keep)
    F4["GTSQA L25>topk25"] = reader_pair([f"readerD_lhdL_25_s{s}" for s in (42, 43, 44)], "readerD_topk_25_r1", gts_keep)
    F4["GTSQA vhdS50>L50"] = reader_pair([f"readerD_vhdS_50_s{s}" for s in (42, 43, 44)],
                                         None) if False else None
    A = [reader_em(f"readerD_vhdS_50_s{s}") for s in (42, 43, 44)]
    B = [reader_em(f"readerD_lhdL_50_s{s}") for s in (42, 43, 44)]
    A = [a for a in A if a]; B = [b for b in B if b]
    if A and B:
        ids = sorted(set(A[0]) & set(B[0]))
        F4["GTSQA vhdS50>L50"] = boot(np.array([np.mean([x[i] for x in A]) for i in ids]),
                                      np.array([np.mean([x[i] for x in B]) for i in ids]))
    F4["GTSQA U50>topk50"] = reader_pair([f"readerD_lhdU_50_s{s}" for s in (42, 43, 44)], "readerD_topk_50_r1", gts_keep)
    F4["GTSQA L100>topk100"] = reader_pair(["readerD_lhdL_100_s42"], "readerD_topk_100_r1", gts_keep)
    F4["GTSQA L100>L50"] = reader_pair(["readerD_lhdL_100_s42"], "readerD_lhdL_50_s42", gts_keep)
    F4["GTSQA U100>topk100"] = reader_pair(["readerD_lhdU_100_s42"], "readerD_topk_100_r1", gts_keep)
    F4["GTSQA vhdS100>L100"] = reader_pair(["readerD_vhdS_100_s42"], "readerD_lhdL_100_s42", gts_keep)
    F4["Qwen L50>topk50"] = reader_pair(["readerQ_lhdL_50"], "readerQ_topk_50", gts_keep)
    F4["CWQ L50>topk50"] = reader_pair(["reader_cwq_lhdL_50"], "reader_cwq_topk_50", cwq_keep)
    F4["CWQ U50>topk50"] = reader_pair(["reader_cwq_lhdU_50"], "reader_cwq_topk_50", cwq_keep)
    F4["CWQ vhdS50>L50"] = reader_pair(["readerD_vhdS_50_cwq"], "reader_cwq_lhdL_50", cwq_keep)
    F4["WebQSP L50>topk50"] = reader_pair(["reader_webqsp_lhdL_50_all"], "reader_webqsp_topk_50_all", wq_keep)
    F4["WebQSP vhdS50>L50"] = reader_pair(["readerD_vhdS_50_webqsp"], "reader_webqsp_lhdL_50_all", wq_keep)
    F4["posthoc GTSQA startL50>L50"] = reader_pair(["readerD_lhdL_50_start_s42"], "readerD_lhdL_50_s42", gts_keep)
    F4["posthoc CWQ startL50>L50"] = reader_pair(["reader_cwq_lhdL_50_start"], "reader_cwq_lhdL_50", cwq_keep)
    F4["posthoc WebQSP startL50>L50"] = reader_pair(["reader_webqsp_lhdL_50_all_start"], "reader_webqsp_lhdL_50_all", wq_keep)
    F4 = {k: v for k, v in F4.items() if v}
    adj = holm([F4[k]["p"] for k in F4])
    for k, a in zip(F4, adj): F4[k]["p_holm"] = float(a)
    claims["F4"] = F4
    for k, v in F4.items():
        print(f"  {k:20s} {v['diff']:+.4f} [{v['lo']:+.4f},{v['hi']:+.4f}] p={v['p']:.2g} holm={v['p_holm']:.2g}", flush=True)

    print("== F5 mechanism", flush=True)
    F5 = {}
    F5["P_gold L>U@50"] = boot(avg_pg(Lc, ids_f1), avg_pg(Uc, ids_f1))
    claims["F5"] = F5
    v = F5["P_gold L>U@50"]
    print(f"  P_gold L-U {v['diff']:+.4f} [{v['lo']:+.4f},{v['hi']:+.4f}] p={v['p']:.2g}", flush=True)
    # equal-recall check at K=50
    claims["F5"]["recall_L@50"] = float(np.mean(avg(Lc, ids_f1, 50)))
    claims["F5"]["recall_U@50"] = float(np.mean(avg(Uc, ids_f1, 50)))

    print("== F6 reader interventions (from analysis.json)", flush=True)
    p = os.path.join(ROOT, "ext", "reader_int", "analysis.json")
    claims["F6"] = json.load(open(p))["pos_vs_orig"] if os.path.exists(p) else None

    json.dump(claims, open(OUT, "w"), indent=1)
    print("\nsaved", OUT)


if __name__ == "__main__":
    main()
