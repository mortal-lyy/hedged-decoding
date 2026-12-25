# -*- coding: utf-8 -*-
import json, os
L = r"D:\scsa_work\runs\lhd"
rows = [("lhdL", "main: label obj., union set, ranker feats, eps 0.01, temperature"), ("aL_eps0", "no inclusion (eps 0)"), ("aL_eps03", "eps 0.03"),
        ("aL_baseset", "base-only hypothesis set (+ranker feats)"), ("aL_norank", "union set, ranker features zeroed"), ("lhd_e4", "base-only set, no ranker (label obj.)"),
        ("aL_notemp", "no temperature head"), ("lhdU", "recall objective (otherwise main)")]
out = {}
for n, d in rows:
    p = os.path.join(L, f"metrics_{n}_s42.json")
    if not os.path.exists(p): print(n, "missing"); continue
    m = json.load(open(p))["by_split"]; a = {K: m[f"{K}|ALL"]["lhd"] for K in (25, 50, 100)}; u = m["50|unseen_graph_type"]["lhd"]; f = m["50|ALL"]["lhd-fixed"]; v = m["50|ALL"]["lhd-vhd"]
    out[n] = dict(all=[a[25], a[50], a[100]], unseen50=u, d_fixed50=f, d_vhd50=v, desc=d)
    print(f"{n:11s} {a[25]:.3f} {a[50]:.3f} {a[100]:.3f} | unseen@50 {u:.3f} | vs fixed@50 {f[0]:+.3f} [{f[1]:+.3f},{f[2]:+.3f}] | vs vhd@50 {v[0]:+.3f}  {d}")
json.dump(out, open(os.path.join(L, "a4_ablation_summary_s42.json"), "w"), indent=1)
