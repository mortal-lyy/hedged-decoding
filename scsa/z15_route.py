# -*- coding: utf-8 -*-
"""S5: question-level routing analysis.

Features available before reading (question features from the built hypothesis set + base-score
statistics). Label: per-question recall@50 gain of lhdL over top-k (seed 42).
Reports (a) out-of-fold AUC for "hedging helps", (b) a threshold policy that routes low-gain
questions to top-k (skipping construction), its recall loss vs always-hedge and the construction
saving, (c) the oracle per-question budget over K in {25,50,100}.

python z15_route.py
"""
import json, os, pickle
import numpy as np

import z13_ci as z

ROOT = r"D:\scsa_work\runs"
OUT = os.path.join(ROOT, "ext", "z15_route.json")


def softmax_ent(x):
    p = np.exp(x - x.max()); p = p / p.sum()
    return float(-(p * np.log(p + 1e-12)).sum())


def main():
    feats = z.feats_of("featsU_test_s42.pkl")
    scores = z.scores_of("scores_full_gte_test_s42.pkl")
    items = z.build_items(feats, scores)
    ck = z.ckpt("lhdL_s42.pt")
    lc = z.eval_cell(items, scores, ck)
    tk = z.topk_cell(items, scores)
    ids = sorted(set(lc) & set(tk))
    diff = np.array([lc[i]["r"][50] - tk[i]["r"][50] for i in ids])
    y = (diff > 0).astype(int)
    rows = []
    for qid in ids:
        q = feats[qid]; s = np.asarray(scores[qid], dtype=np.float64)
        top = np.sort(s)[::-1]
        top1 = float(top[0]); margin = float((top[0] - top[1]) / (abs(top[0]) + 1e-6)) if len(top) > 1 else 1.0
        share = float((s >= 0.9 * top[0]).mean())
        ent = softmax_ent(top[:20])
        rows.append(list(np.asarray(q["qfeats"], dtype=np.float64)) + [np.log1p(len(s)), top1, margin, share, ent])
    X = np.array(rows)
    print(f"n={len(ids)} hedge_helps={y.mean():.3f} mean_gain={diff.mean():+.4f} "
          f"gain>0.1={np.mean(diff > 0.1):.3f}", flush=True)
    out = dict(n=len(ids), hedge_helps=float(y.mean()), mean_gain=float(diff.mean()))
    # out-of-fold predictions
    p_oof = np.zeros(len(ids))
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import StratifiedKFold
        from sklearn.metrics import roc_auc_score
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        for tr, te in skf.split(X, y):
            sc = StandardScaler().fit(X[tr])
            mdl = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(X[tr]), y[tr])
            p_oof[te] = mdl.predict_proba(sc.transform(X[te]))[:, 1]
        auc = float(roc_auc_score(y, p_oof))
    except Exception as e:
        print("sklearn unavailable, fallback to margin heuristic:", e)
        m = X[:, -4] if X.shape[1] >= 4 else X[:, -1]
        p_oof = 1.0 - (m - m.min()) / (m.max() - m.min() + 1e-9)
        auc = float("nan")
    out["auc"] = auc
    print(f"out-of-fold AUC={auc:.3f}", flush=True)
    lrec = np.array([lc[i]["r"][50] for i in ids])
    trec = np.array([tk[i]["r"][50] for i in ids])
    curve = []
    for thr in np.unique(np.round(p_oof, 2)):
        pick = p_oof >= thr
        rec = np.where(pick, lrec, trec).mean()
        curve.append(dict(thr=float(thr), recall=float(rec), loss=float(lrec.mean() - rec),
                          skip=float(1 - pick.mean())))
    best = None
    for c in curve:
        if c["loss"] <= 0.005 and (best is None or c["skip"] > best["skip"]):
            best = c
    out["policy_curve"] = curve
    out["policy"] = best
    print(f"always hedge={lrec.mean():.4f} always topk={trec.mean():.4f}")
    if best:
        print(f"policy: thr={best['thr']:.2f} recall={best['recall']:.4f} loss={best['loss']:+.4f} "
              f"skip_construction={best['skip']:.1%}", flush=True)
    orec = np.array([max(lc[i]["r"][K] for K in (25, 50, 100)) for i in ids])
    out["oracle_budget"] = dict(fixed50=float(lrec.mean()), oracle=float(orec.mean()),
                                gap=float(orec.mean() - lrec.mean()),
                                share_25=float(np.mean([lc[i]["r"][25] >= lc[i]["r"][50] for i in ids])))
    print(f"oracle per-question K: {orec.mean():.4f} vs fixed50 {lrec.mean():.4f} "
          f"(gap {orec.mean()-lrec.mean():+.4f}; K25 suffices on {out['oracle_budget']['share_25']:.1%})", flush=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
