# -*- coding: utf-8 -*-
"""E11 analysis: VHD against the framework variants on GTSQA (3 seeds), CWQ, WebQSP; paired-bootstrap CIs; class breakdown;
verification diagnostics per split; verifier-only answer baseline; reader EM; token accounting.  Prints a summary and writes
D:\\scsa_work\\runs\\e11_summary.json.  Safe to run while E11 is still in progress (missing files are skipped)."""
import json, os, pickle, re, numpy as np
from collections import defaultdict
from assemble import evaluate

R = r"D:\scsa_work\runs"; P = r"D:\scsa_work\data\proc"
KS = [25, 50, 100]; rng = np.random.default_rng(0)
ID = re.compile(r"\s*\((?:Q|P)\d+\)\s*$"); clean = lambda s: ID.sub("", s).strip()
S = {}


def exists(*names): return all(os.path.exists(os.path.join(R, n)) for n in names)


def ci(d):
    d = np.asarray(d, float); n = len(d); b = np.array([d[rng.integers(0, n, n)].mean() for _ in range(2000)])
    lo, hi = np.percentile(b, [2.5, 97.5]); return float(d.mean()), float(lo), float(hi)


def recall_table(recs, sel_base, sel_vhd, strategies_base, strategies_vhd):
    per = defaultdict(dict)  # (strategy,k) -> {qid: recall}
    for r in recs:
        qid = r["id"]
        for st in strategies_base:
            for k in KS:
                if qid in sel_base and (st, k) in sel_base[qid]: per[(st, k)][qid] = evaluate(r, sel_base[qid][(st, k)], k)["recall"]
        for st in strategies_vhd:
            for k in KS:
                if sel_vhd and qid in sel_vhd and (st, k) in sel_vhd[qid]: per[(st, k)][qid] = evaluate(r, sel_vhd[qid][(st, k)], k)["recall"]
    return per


# ---------------------------------------------------------------------------------------------------------------------
# GTSQA
# ---------------------------------------------------------------------------------------------------------------------
test = [r for r in pickle.load(open(os.path.join(P, "test.pkl"), "rb")) if r["gold_mask"].sum() > 0 and r["seed_ids"]]
byid = {r["id"]: r for r in test}
splits = ["ALL", "in_distribution", "unseen_relation_type", "unseen_graph_type"]
gt = {"recall": {}, "ci": {}, "class": {}, "verify": {}}
seed_tabs = {}
for seed in (42, 43, 44):
    if not exists(f"final2_s{seed}_sel.pkl", f"sel_vhd_s{seed}.pkl"): continue
    sb = pickle.load(open(os.path.join(R, f"final2_s{seed}_sel.pkl"), "rb")); sv = pickle.load(open(os.path.join(R, f"sel_vhd_s{seed}.pkl"), "rb"))
    per = recall_table(test, sb, sv, ["topk", "star", "mix", "ecd"], ["vhd2", "vhd3"])
    seed_tabs[seed] = per
    for (st, k), d in per.items():
        for sp in splits:
            ids = [q for q in d if sp == "ALL" or sp in byid[q]["test_type"]]
            gt["recall"].setdefault(f"{st}|{k}|{sp}", []).append(float(np.mean([d[q] for q in ids])) if ids else None)
    if seed == 42:
        for k in KS:
            for a, b in (("vhd2", "star"), ("vhd2", "ecd"), ("vhd3", "star"), ("vhd3", "ecd"), ("vhd3", "vhd2"), ("vhd2", "topk"), ("vhd3", "topk")):
                if (a, k) in per and (b, k) in per:
                    ids = sorted(set(per[(a, k)]) & set(per[(b, k)]))
                    for sp in ("ALL", "unseen_graph_type"):
                        sub = [q for q in ids if sp == "ALL" or sp in byid[q]["test_type"]]
                        gt["ci"][f"{a}-{b}|{k}|{sp}"] = ci([per[(a, k)][q] - per[(b, k)][q] for q in sub])
        # class breakdown
        for k in KS:
            for st in ("topk", "star", "ecd", "vhd2", "vhd3"):
                if (st, k) not in per: continue
                for cl, f in (("1seed", lambda r: len(r["seed_ids"]) == 1), ("2seed", lambda r: len(r["seed_ids"]) == 2), ("3+seed", lambda r: len(r["seed_ids"]) >= 3),
                              ("1seed_chain_d3", lambda r: len(r["seed_ids"]) == 1 and max(r["sketch"]["seed_depths"]) >= 3)):
                    ids = [q for q in per[(st, k)] if f(byid[q])]
                    gt["class"][f"{st}|{k}|{cl}"] = (float(np.mean([per[(st, k)][q] for q in ids])), len(ids))
print("== GTSQA recall@K (mean over available seeds; n seeds = %d)" % len(seed_tabs))
for sp in splits:
    for k in KS:
        row = []
        for st in ("topk", "star", "mix", "ecd", "vhd2", "vhd3"):
            v = [x for x in gt["recall"].get(f"{st}|{k}|{sp}", []) if x is not None]
            row.append(f"{st}={np.mean(v):.3f}±{np.std(v):.3f}" if v else f"{st}=NA")
        print(f"  {sp[:14]:14s} K={k:3d} " + " ".join(row))
print("== GTSQA paired-bootstrap CIs (seed 42)")
for key, (d, lo, hi) in sorted(gt["ci"].items()):
    print(f"  {key:34s} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
print("== GTSQA class breakdown (seed 42, recall)")
for k in KS:
    print(f"  K={k}: " + " | ".join(f"{cl}: " + " ".join(f"{st}={gt['class'][f'{st}|{k}|{cl}'][0]:.3f}" for st in ("topk", "star", "ecd", "vhd2", "vhd3") if f"{st}|{k}|{cl}" in gt["class"]) for cl in ("1seed", "1seed_chain_d3", "2seed", "3+seed")))

# verification diagnostics and verifier-only EM (seed 42)
def em_match(pred, golds):
    p = pred.strip().replace(" ", "").lower()
    return any(p == g or g in p or p in g for g in (x.strip().replace(" ", "").lower() for x in golds) if g)

for variant in ("vhd2", "vhd3"):
    f = os.path.join(R, f"{variant}_gtsqa_s42_metrics.json")
    if not os.path.exists(f): continue
    M = json.load(open(f)); st_ = M["stages"]; diag = defaultdict(lambda: defaultdict(list))
    for qid, o in st_.items():
        r = byid[int(qid)]; ans = set(r["answer_ids"]); golds = [clean(r["ent_labels"][a]) for a in r["answer_ids"]]
        v_only = em_match(clean(r["ent_labels"][o["picks"][0]]), golds) if o["picks"] else False
        for sp in splits:
            if sp == "ALL" or sp in r["test_type"]:
                diag[sp]["S_hit"].append(any(v in ans for v in o["S"])); diag[sp]["v1"].append(bool(o["picks"] and o["picks"][0] in ans))
                diag[sp]["v3"].append(any(v in ans for v in o["picks"])); diag[sp]["verifier_only_em"].append(v_only)
                diag[sp]["tokens"].append(o["tokR"] + o["tokB"])
    gt["verify"][variant] = {sp: {k: float(np.mean(v)) for k, v in d.items()} for sp, d in diag.items()}
    print(f"== {variant} verification diagnostics (seed 42): " + " | ".join(f"{sp[:12]}: shortlist {d['S_hit']:.3f} v@1 {d['v1']:.3f} v@3 {d['v3']:.3f} verifier-only EM {d['verifier_only_em']:.3f} tok {d['tokens']:.0f}" for sp, d in gt["verify"][variant].items()))
S["gtsqa"] = gt

# ---------------------------------------------------------------------------------------------------------------------
# readers
# ---------------------------------------------------------------------------------------------------------------------
def reader_stats(name):
    f = os.path.join(R, name + ".json")
    if not os.path.exists(f): return None
    d = json.load(open(f, encoding="utf-8")); v = list(d.values())
    return {"em": float(np.mean([str(x["em"]) == "True" for x in v])), "tokens": float(np.mean([float(x["tokens"]) for x in v])), "n": len(v), "_d": d}

rd = {}
for name in ("readerD_topk_25_r1", "readerD_topk_50_r1", "readerD_star_25_r1", "readerD_star_50_r1", "readerD_star_100_r1", "readerD_ecd_25_r1", "readerD_ecd_50_r1",
             "readerD_vhd2_25_r1", "readerD_vhd2_50_r1", "readerD_vhd3_25_r1", "readerD_vhd3_50_r1",
             "readerQ_topk_50", "readerQ_star_25", "readerQ_star_50", "readerQ_ecd_50", "readerQ_vhd2_25", "readerQ_vhd2_50", "readerQ_vhd3_25", "readerQ_vhd3_50",
             "reader_cwq_topk_50", "reader_cwq_star_50", "reader_cwq_ecd_50", "reader_cwq_vhd2_50", "reader_cwq_vhd3_50"):
    s = reader_stats(name)
    if s: rd[name] = s
print("== reader EM-Hits (mean prompt tokens)")
for name, s in rd.items():
    print(f"  {name:24s} EM {s['em']:.3f} tokens {s['tokens']:.0f} n={s['n']}")
em_ci = {}
for a, b in (("readerD_vhd2_50_r1", "readerD_star_50_r1"), ("readerD_vhd3_50_r1", "readerD_star_50_r1"), ("readerD_vhd2_25_r1", "readerD_star_25_r1"), ("readerD_vhd3_25_r1", "readerD_star_25_r1"),
             ("readerD_vhd2_25_r1", "readerD_star_50_r1"), ("readerD_vhd3_25_r1", "readerD_star_100_r1"), ("readerD_vhd2_50_r1", "readerD_topk_50_r1"),
             ("readerQ_vhd2_50", "readerQ_star_50"), ("readerQ_vhd3_50", "readerQ_star_50"), ("readerQ_vhd3_25", "readerQ_star_50"),
             ("reader_cwq_vhd2_50", "reader_cwq_star_50"), ("reader_cwq_vhd3_50", "reader_cwq_star_50")):
    if a in rd and b in rd:
        A, B = rd[a]["_d"], rd[b]["_d"]; ids = sorted(set(A) & set(B))
        em_ci[f"{a} - {b}"] = ci([float(str(A[i]["em"]) == "True") - float(str(B[i]["em"]) == "True") for i in ids])
print("== reader EM paired CIs")
for k, (d, lo, hi) in em_ci.items(): print(f"  {k:46s} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
S["readers"] = {k: {kk: vv for kk, vv in v.items() if kk != "_d"} for k, v in rd.items()}; S["reader_ci"] = em_ci

# ---------------------------------------------------------------------------------------------------------------------
# CWQ and WebQSP
# ---------------------------------------------------------------------------------------------------------------------
for ds, pkl, base_sel in (("cwq", "cwq_test.pkl", "final_cwq_s{seed}_sel.pkl"), ("webqsp", "webqsp_test.pkl", None)):
    recs = [r for r in pickle.load(open(os.path.join(P, pkl), "rb")) if r["gold_mask"].sum() > 0 and r["seed_ids"]]
    out = {}
    for seed in (42, 43, 44):
        vf = f"sel_vhd_{ds}_s{seed}.pkl"
        if not exists(vf): continue
        sv = pickle.load(open(os.path.join(R, vf), "rb"))
        sb = pickle.load(open(os.path.join(R, base_sel.format(seed=seed)), "rb")) if base_sel and exists(base_sel.format(seed=seed)) else {}
        if ds == "webqsp" and exists("sel_webqsp_s42.pkl"): sb = pickle.load(open(os.path.join(R, "sel_webqsp_s42.pkl"), "rb"))
        per = recall_table(recs, sb, sv, ["topk", "star", "mix", "ecd"], ["vhd2", "vhd3"])
        row = {}
        for k in KS:
            for st in ("topk", "star", "ecd", "vhd2", "vhd3"):
                if (st, k) in per: row[f"{st}|{k}"] = float(np.mean(list(per[(st, k)].values())))
            for a, b in (("vhd2", "star"), ("vhd3", "star"), ("vhd2", "topk")):
                if (a, k) in per and (b, k) in per:
                    ids = sorted(set(per[(a, k)]) & set(per[(b, k)])); row[f"ci {a}-{b}|{k}"] = ci([per[(a, k)][q] - per[(b, k)][q] for q in ids])
        out[seed] = row
        print(f"== {ds} seed {seed}: " + " ".join(f"{k}={v:.3f}" for k, v in row.items() if not k.startswith("ci")))
        for k, v in row.items():
            if k.startswith("ci"): print(f"    {k}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
    S[ds] = {str(k): v for k, v in out.items()}

json.dump(S, open(os.path.join(R, "e11_summary.json"), "w"), indent=1, default=float)
print("summary written")
