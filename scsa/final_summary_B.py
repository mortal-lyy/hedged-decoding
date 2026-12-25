# -*- coding: utf-8 -*-
"""Final summary for the ranker-free main method (lhdB): GTSQA 3 seeds (recall, readers), ablation (seed 42), CWQ 3 seeds + full-test Hit/F1, WebQSP."""
import json, os, numpy as np
R = r"D:\scsa_work\runs"; L = os.path.join(R, "lhd"); SEEDS = (42, 43, 44); KS = (25, 50, 100)
def bs(p): return json.load(open(p))["by_split"] if os.path.exists(p) else None
def ms(v): a = np.array([x for x in v if x is not None and not np.isnan(x)]); return f"{a.mean():.3f}±{a.std():.3f}" if len(a) > 1 else (f"{a.mean():.3f}" if len(a) else "—")
def em(n):
    p = os.path.join(R, n + ".json")
    if not os.path.exists(p): return None
    d = json.load(open(p, encoding="utf-8"))
    if any(v.get("error") for v in d.values()): return None
    return float(np.mean([str(v["em"]) == "True" for v in d.values()]))
print("== GTSQA recall (3 seeds): ALL @25/50/100 | unseen structure @25/50/100")
for name, pat, key in (("Top-K", "metrics_lhdB_s{s}.json", "topk"), ("Star", "metrics_lhdB_s{s}.json", "star"), ("ECD", "metrics_lhdB_s{s}.json", "ecd"), ("fixed (hard-val)", "metrics_lhdB_s{s}.json", "fixed"), ("VHD", "metrics_lhdB_s{s}.json", "vhd"),
                       ("MAIN lhdB (no ranker, label)", "metrics_lhdB_s{s}.json", "lhd"), ("lhdL (+ranker, label)", "metrics_lhdL_s{s}.json", "lhd"), ("lhdU (+ranker, recall)", "metrics_lhdU_s{s}.json", "lhd")):
    cells = []
    for split in ("ALL", "unseen_graph_type"):
        for K in KS:
            cells.append(ms([bs(os.path.join(L, pat.format(s=s)))[f"{K}|{split}"][key] for s in SEEDS if bs(os.path.join(L, pat.format(s=s)))]))
    print(f"{name:30s} " + " ".join(c.rjust(12) for c in cells))
st = [[json.load(open(os.path.join(R, f"vhdS_gtsqa_s{s}_metrics.json")))["by_split"][f"{K}|{sp}"]["recall"] for s in SEEDS] for sp in ("ALL", "unseen_graph_type") for K in KS]
print(f"{'stacked (learned posterior + VHD)':30s} " + " ".join(ms(v).rjust(12) for v in st))
print("== paired differences (seed-wise mean) lhdB − fixed / − VHD / − Star at K=25/50/100")
for b in ("fixed", "vhd", "star"):
    print(f"  lhdB - {b}: " + " ".join(f"{np.mean([bs(os.path.join(L, f'metrics_lhdB_s{s}.json'))[f'{K}|ALL'][f'lhd-{b}'][0] for s in SEEDS]):+.3f}" for K in KS))
print("== DeepSeek EM @25/@50 (3 seeds) and Qwen (seed 42)")
for name, pat in (("MAIN lhdB", "readerD_lhdB_{K}_s{s}"), ("lhdL (+ranker)", "readerD_lhdL_{K}_s{s}"), ("lhdU", "readerD_lhdU_{K}_s{s}"), ("stacked", "readerD_vhdS_{K}_s{s}")):
    print(f"{name:20s} " + " | ".join(ms([em(pat.format(K=K, s=s)) for s in SEEDS]) for K in (25, 50)))
print(f"{'VHD (s42)':20s} " + " | ".join(f"{em(f'readerD_vhd3_{K}_r1'):.3f}" for K in (25, 50)) + f"   {'Star (s42)':12s} " + " | ".join(f"{em(f'readerD_star_{K}_r1'):.3f}" for K in (25, 50)))
print("Qwen s42: " + ", ".join(f"{n}={em(n):.3f}" for n in ("readerQ_star_50", "readerQ_vhd3_50", "readerQ_lhdB_25", "readerQ_lhdB_50", "readerQ_lhdL_50", "readerQ_vhdS_50") if em(n) is not None))
print("== ablation (seed 42, GTSQA, @25/50/100 | vs fixed@50 [CI])")
for n, d in (("lhdB", "MAIN: label obj., inclusion 1%, temperature, base candidates"), ("bB_eps0", "no inclusion"), ("bB_eps03", "inclusion 3%"), ("bB_notemp", "no temperature head"), ("bB_recall", "soft-recall objective"), ("bB_triple", "triple-listwise objective"), ("bB_n1400", "1,400 training questions"), ("lhdL", "+ ranker candidates & features"), ("lhdU", "+ ranker, soft-recall objective")):
    m = bs(os.path.join(L, f"metrics_{n}_s42.json"))
    if m is None: print(n, "missing"); continue
    f = m["50|ALL"]["lhd-fixed"]; print(f"{n:10s} " + " ".join(f"{m[f'{K}|ALL']['lhd']:.3f}" for K in KS) + f" | {f[0]:+.3f} [{f[1]:+.3f},{f[2]:+.3f}]  {d}")
print("== CWQ recall (2,831), 3 seeds")
for name, pat, key in (("Star", "metrics_lhdB_cwq_s{s}.json", "star"), ("ECD", "metrics_lhdB_cwq_s{s}.json", "ecd"), ("fixed (cwq_val)", "metrics_lhdB_cwq_s{s}.json", "fixed"), ("VHD", "metrics_lhdB_cwq_s{s}.json", "vhd"), ("MAIN lhdB", "metrics_lhdB_cwq_s{s}.json", "lhd"), ("lhdL (+ranker)", "metrics_lhdL_cwq_s{s}.json", "lhd")):
    print(f"{name:20s} " + " ".join(ms([bs(os.path.join(L, pat.format(s=s)))[f"{K}|ALL"][key] for s in SEEDS if bs(os.path.join(L, pat.format(s=s)))]).rjust(12) for K in KS))
print("== WebQSP (seed 42)")
w = bs(os.path.join(L, "metrics_lhdB_webqsp_s42.json"))
for key in ("topk", "star", "vhd", "lhd"): print(f"{key:8s} " + " ".join(f"{w[f'{K}|ALL'][key]:.3f}" for K in KS))
