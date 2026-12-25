# -*- coding: utf-8 -*-
"""Summarise E13 (learned hedged decoding) test metrics into one table.  Reads runs\lhd\metrics_*.json.
python e13_summary.py --seed 42 [--variants lhd,lhd_label,...]"""
import argparse, json, os
L = r"D:\scsa_work\runs\lhd"
DESC = {"lhd": "round-1 weight net (no inclusion, recall obj.)", "lhd_label": "round-1, HHR label obj. (no inclusion)", "lhd_notemp": "round-1, no temperature",
        "lhd_n1400": "round-1, 1,400 train q", "lhd_n4200": "round-1, 4,200 train q",
        "lhd_e1": "eps 0.01, recall obj., hard-only", "lhd_e2": "eps 0.01, recall obj., all q", "lhd_e3": "eps 0.01, triple-listwise obj., hard-only",
        "lhd_e4": "eps 0.01, HHR label obj., hard-only", "lhd_e5": "no inclusion, recall obj., hard-only", "lhd_e6": "eps 0.01, recall obj., held-out only",
        "pol_p1": "configuration policy, all q", "pol_p2": "configuration policy, hard-only"}
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--variants", default=",".join(DESC)); args = ap.parse_args()
rows = []
for v in args.variants.split(","):
    p = os.path.join(L, f"metrics_{v}_s{args.seed}.json")
    if not os.path.exists(p): continue
    m = json.load(open(p)); bs = m["by_split"]
    r = {"variant": v, "desc": DESC.get(v, "")}
    for K in (25, 50, 100):
        a = bs[f"{K}|ALL"]; u = bs[f"{K}|unseen_graph_type"]
        r[f"all@{K}"] = a["lhd"]; r[f"unseen@{K}"] = u["lhd"]
        r[f"d_star@{K}"] = a["lhd-star"][0]; r[f"d_fixed@{K}"] = a["lhd-fixed"][0]; r[f"d_vhd@{K}"] = a["lhd-vhd"][0]
        r[f"ci_fixed@{K}"] = a["lhd-fixed"][1:]
    bc = m["by_class"]; key = "50|3+seed" if "50|3+seed" in bc else "3+seed"
    r["3+seed@50"] = bc[key]["lhd"]; r["2seed_maxd2@50"] = bc[key.replace("3+seed", "2seed_maxd2")]["lhd"]; r["1seed_d3@50"] = bc[key.replace("3+seed", "1seed_chain_d3")]["lhd"]
    rows.append(r)
ref = json.load(open(os.path.join(L, f"metrics_{rows[0]['variant']}_s{args.seed}.json")))["by_split"]
print(f"seed {args.seed} | references K=25/50/100: star " + "/".join(f"{ref[f'{K}|ALL']['star']:.3f}" for K in (25, 50, 100)) + " | ecd " + "/".join(f"{ref[f'{K}|ALL']['ecd']:.3f}" for K in (25, 50, 100)) +
      " | fixed(hard-val) " + "/".join(f"{ref[f'{K}|ALL']['fixed']:.3f}" for K in (25, 50, 100)) + " | vhd " + "/".join(f"{ref[f'{K}|ALL']['vhd']:.3f}" for K in (25, 50, 100)))
print(f"{'variant':10s} {'all@25':>7s} {'all@50':>7s} {'all@100':>8s} {'uns@50':>7s} {'d_star50':>9s} {'d_fixed50 [CI]':>24s} {'d_vhd50':>8s} {'3+seed':>7s} {'2s_d2':>7s} {'1s_d3':>7s}  desc")
for r in rows:
    print(f"{r['variant']:10s} {r['all@25']:7.3f} {r['all@50']:7.3f} {r['all@100']:8.3f} {r['unseen@50']:7.3f} {r['d_star@50']:+9.3f} {r['d_fixed@50']:+8.3f} [{r['ci_fixed@50'][0]:+.3f},{r['ci_fixed@50'][1]:+.3f}] {r['d_vhd@50']:+8.3f} {r['3+seed@50']:7.3f} {r['2seed_maxd2@50']:7.3f} {r['1seed_d3@50']:7.3f}  {r['desc']}")
json.dump(rows, open(os.path.join(L, f"e13_summary_s{args.seed}.json"), "w"), indent=1)
