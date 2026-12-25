# -*- coding: utf-8 -*-
"""Aggregator for the ext outputs (human-readable summary)."""
import glob, json, os

X = r"D:\scsa_work\runs\ext"


def files(pat):
    return sorted(glob.glob(os.path.join(X, pat)))


def tag(f):
    return os.path.basename(f).rsplit(".json", 1)[0]


print("== p5 error decomposition, K=50  (upper/oracle/current | ansErr/allocErr | answerInHyp)")
for f in files("p5_lhd*_s4[234].json"):
    d = json.load(open(f)).get("50")
    if not d: continue
    print(f"{tag(f):16s} up={d['upper']:.3f} orc={d['orc']:.3f} cur={d['cur']:.3f} | ansErr={d['ans_err']:.3f} alloc={d['alloc_err']:+.3f} | aInHyp={d['ans_hit']:.3f}")

print("\n== p1 proposition check, K=50 ALL: F / P_gold / gold_full")
for f in files("p1_lhd*_s4[234].json"):
    d = json.load(open(f)); bs = d.get("by_split", {})
    parts = []
    for st in ("lhd", "fixed", "topk"):
        r = bs.get(f"{st}|50|ALL")
        if r: parts.append(f"{st}: F={r['F']:.3f} P={r['P_gold']:.3f} full={r['gold_full']:.3f}")
    print(f"{tag(f):16s} viol={d.get('proposition_violations')} | " + " | ".join(parts))

print("\n== p2 K=50 ALL: linear / submod-greedy / topk (recall | G / F)")
for f in files("p2_lhd*_s4[234].json"):
    d = json.load(open(f)).get("by_split", {})
    parts = []
    for st in ("linear", "submod", "topk"):
        r = d.get(f"{st}|50|ALL")
        if r: parts.append(f"{st}={r['recall']:.3f}(G{r.get('G', float('nan')):.3f})")
    print(f"{tag(f):16s} " + " ".join(parts))

print("\n== p3 learned-weight mechanism, K=50 ALL")
for f in files("p3_lhd[ULB]*_s4[234].json"):
    d = json.load(open(f)).get("by_split", {})
    row = {k.split("|")[0]: v["recall"] for k, v in d.items() if k.endswith("|50|ALL") and "recall" in v}
    print(f"{tag(f):16s} " + " ".join(f"{k}={v:.3f}" for k, v in sorted(row.items())))

print("\n== p3b fixed-weight ablation K=50 ALL")
for f in files("p3b_lhd[ULB]*_s4[234].json"):
    d = json.load(open(f)).get("by_split", {})
    row = {k.split("|")[0]: v["recall"] for k, v in d.items() if k.endswith("|50|ALL")}
    print(f"{tag(f):16s} " + " ".join(f"{k}={v:.3f}" for k, v in sorted(row.items())))

print("\n== p4 equivalent budget (top-k K needed to match lhd@50)")
for f in files("p4_lhd[ULB]*_s4[234].json"):
    e = json.load(open(f)).get("equiv_budget", {})
    print(f"{tag(f):16s} p50={e.get('p50_topk_K')} mean={e.get('mean_topk_K')} never={e.get('frac_topk_never_reaches')}")

print("\n== p6 transfer (K=50)")
for f in files("p6_*.json"):
    d = json.load(open(f))
    ks = [k for k in d if k.endswith("|50")]
    row = {k: round(d[k]["recall"], 3) for k in ks}
    print(f"{tag(f):24s} {row}")
