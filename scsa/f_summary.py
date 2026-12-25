# -*- coding: utf-8 -*-
import json, os
L = r"D:\scsa_work\runs\lhd"
names = [("lhdU", "main: eps 0.01, recall obj., temperature"), ("f_eps0", "no inclusion (eps 0)"), ("f_eps003", "eps 0.003"), ("f_eps03", "eps 0.03"),
         ("f_label", "HHR label objective"), ("f_triple", "triple-listwise objective"), ("f_notemp", "no temperature head"), ("f_n1400", "1,400 training questions"), ("f_n4200", "4,200 training questions")]
print(f"{'variant':10s} {'all@25':>7s} {'all@50':>7s} {'all@100':>8s} {'uns@50':>7s} {'d_fixed50 [CI]':>24s} {'d_vhd50':>8s}  desc")
out = {}
for n, d in names:
    p = os.path.join(L, f"metrics_{n}_s42.json")
    if not os.path.exists(p): print(n, "missing"); continue
    m = json.load(open(p))["by_split"]; a = {K: m[f"{K}|ALL"] for K in (25, 50, 100)}
    out[n] = {"all": [a[K]["lhd"] for K in (25, 50, 100)], "unseen50": m["50|unseen_graph_type"]["lhd"], "d_fixed50": a[50]["lhd-fixed"], "d_vhd50": a[50]["lhd-vhd"], "desc": d}
    print(f"{n:10s} {a[25]['lhd']:7.3f} {a[50]['lhd']:7.3f} {a[100]['lhd']:8.3f} {m['50|unseen_graph_type']['lhd']:7.3f} {a[50]['lhd-fixed'][0]:+8.3f} [{a[50]['lhd-fixed'][1]:+.3f},{a[50]['lhd-fixed'][2]:+.3f}] {a[50]['lhd-vhd'][0]:+8.3f}  {d}")
json.dump(out, open(os.path.join(L, "f_ablation_summary_s42.json"), "w"), indent=1)
