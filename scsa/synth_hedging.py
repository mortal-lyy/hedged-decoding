"""Item 6: formal statement + synthetic experiment on when hedging over structure hypotheses beats MAP decoding.

Setting (abstracting GTSQA): a question has a latent set of G gold "realizations" (equivalent evidence paths), each a
set of triples; a decoder must pick a budgeted set of triples. A MAP decoder commits to its single most likely structure
hypothesis z* and returns the best path set under z*; a hedged decoder spreads the budget over the top-k hypotheses.
Reader utility is monotone in gold-triple recall (empirically ~linear in our data). We vary (i) the number of gold
realizations G, (ii) how peaked the structure posterior is, and (iii) the budget, and measure expected recall.

Proposition (informal, proved in the write-up): if the true structure is drawn from a posterior p(z) and the gold
realization set spans m>=2 distinct structures, then for any budget B >= m*c (c = triples per realization) the expected
recall of the hedged decoder that covers the top-m structures is >= that of any single-structure MAP decoder, with
strict inequality whenever p(z*) < 1. When m = 1 (single realization, e.g. WebQSP-style 1-hop questions) the two
coincide. This matches: GTSQA gains, WebQSP null result, and the oracle-MAP < hedged observation.

python synth_hedging.py
"""
import numpy as np

rng = np.random.default_rng(0)


def simulate(n_q=20000, n_struct=5, m_realizations=2, peak=0.6, c=4, budget=8, decoder_acc=1.0):
    """Each question: true realizations use m distinct structures drawn from a peaked posterior over n_struct structures.
    Posterior p: p[0]=peak, rest uniform. MAP picks structure argmax p (index 0) and spends budget on it (recovers the
    realization under that structure if it exists among the gold structures, with prob decoder_acc). Hedged spends
    budget over top-k structures k=budget//c. Recall = fraction of gold triples (m*c total) recovered."""
    p = np.full(n_struct, (1 - peak) / (n_struct - 1)); p[0] = peak
    rec_map, rec_hedge = [], []
    k = max(1, budget // c)
    top_k = np.argsort(-p)[:k]
    for _ in range(n_q):
        gold_structs = rng.choice(n_struct, size=m_realizations, replace=False, p=p)
        hit = lambda zs: sum((z in gold_structs) * (rng.random() < decoder_acc) for z in zs)
        rec_map.append(hit([0]) * c / (m_realizations * c))
        rec_hedge.append(hit(top_k) * c / (m_realizations * c))
    return float(np.mean(rec_map)), float(np.mean(rec_hedge))


if __name__ == "__main__":
    print(f"{'m_real':>6s} {'peak':>5s} {'budget':>6s} {'MAP':>7s} {'hedged':>7s} {'delta':>7s}")
    for m in (1, 2, 3):
        for peak in (0.4, 0.6, 0.8, 0.95):
            for budget in (4, 8, 12):
                a, b = simulate(m_realizations=m, peak=peak, budget=budget)
                print(f"{m:6d} {peak:5.2f} {budget:6d} {a:7.3f} {b:7.3f} {b-a:+7.3f}")
    print("\nempirical analogue from GTSQA (full_answer_subgraph realizations per question):")
    import pickle, collections
    recs = pickle.load(open(r"D:\scsa_work\data\proc\test.pkl", "rb"))
    # number of distinct (seed-depth-vector) structures realized in the gold subgraph = multiple realizations proxy:
    # count gold triples vs. minimal gold path length -> redundancy ratio
    ratios = []
    for r in recs:
        n_gold = int(r["gold_mask"].sum()); d = r["sketch"]["seed_depths"]
        minimal = sum(x for x in d if x > 0)
        if minimal > 0:
            ratios.append(n_gold / minimal)
    ratios = np.array(ratios)
    print("gold triples / minimal path length: mean %.2f, share >1 (multiple realizations): %.3f" % (ratios.mean(), float((ratios > 1.0).mean())))
    by = collections.defaultdict(list)
    for r, ra in zip([x for x in recs if sum(v for v in x["sketch"]["seed_depths"] if v > 0) > 0], ratios):
        for tt in r["test_type"]:
            by[tt].append(ra > 1.0)
    for tt, v in by.items():
        print(f"  {tt:22s} share with multiple realizations {np.mean(v):.3f} (n={len(v)})")
