# -*- coding: utf-8 -*-
"""E4: credibility of configuration selection.  For each seed: 48-config grid on hard-val, val (600) and test — which config each
validation set picks, what it scores on test, test-optimal config, and per-question oracle; dispersion of the 48 configs on test."""
import json, os, numpy as np
G = r"D:\scsa_work\runs\lhd\grid"; R = r"D:\scsa_work\runs"
KS = (25, 50, 100)
def load(p):
    g = json.load(open(p))["per_question"]; cf = sorted({k.rsplit("|", 1)[0] for k in next(iter(g.values()))["grid"]})
    M = {K: np.array([[q["grid"][f"{c}|{K}"] for c in cf] for q in g.values()]) for K in KS}
    return cf, M
out = {}
for s in (42, 43, 44):
    files = {"hardval": os.path.join(R, "lhd_oracle_hardval_s42.json") if s == 42 else os.path.join(G, f"grid_hardval_s{s}.json"),
             "val": os.path.join(G, f"grid_val_s{s}.json"), "test": os.path.join(R, "lhd_oracle_s42.json") if s == 42 else os.path.join(G, f"grid_test_s{s}.json")}
    if not all(os.path.exists(p) for p in files.values()): print(f"seed {s}: missing", [k for k, p in files.items() if not os.path.exists(p)]); continue
    cf, T = load(files["test"]); _, HV = load(files["hardval"]); _, V = load(files["val"])
    row = {}
    for K in KS:
        t_mean = T[K].mean(0); hv_pick = int(HV[K].mean(0).argmax()); v_pick = int(V[K].mean(0).argmax()); t_pick = int(t_mean.argmax())
        row[K] = dict(hardval_pick=cf[hv_pick], hardval_pick_test=float(t_mean[hv_pick]), val_pick=cf[v_pick], val_pick_test=float(t_mean[v_pick]),
                      test_best=cf[t_pick], test_best_recall=float(t_mean[t_pick]), test_worst=float(t_mean.min()), test_median=float(np.median(t_mean)),
                      oracle=float(T[K].max(1).mean()), regret_hardval=float(t_mean[t_pick] - t_mean[hv_pick]), regret_val=float(t_mean[t_pick] - t_mean[v_pick]),
                      rank_corr_hardval_test=float(np.corrcoef(np.argsort(np.argsort(HV[K].mean(0))), np.argsort(np.argsort(t_mean)))[0, 1]),
                      rank_corr_val_test=float(np.corrcoef(np.argsort(np.argsort(V[K].mean(0))), np.argsort(np.argsort(t_mean)))[0, 1]))
        r = row[K]
        print(f"seed {s} K={K:3d} | hard-val picks {r['hardval_pick']:>10s} -> test {r['hardval_pick_test']:.3f} | val picks {r['val_pick']:>10s} -> {r['val_pick_test']:.3f} | "
              f"test best {r['test_best']:>10s} {r['test_best_recall']:.3f} (worst {r['test_worst']:.3f}, median {r['test_median']:.3f}) | per-q oracle {r['oracle']:.3f} | "
              f"regret hv {r['regret_hardval']:.3f} val {r['regret_val']:.3f} | rank-corr hv {r['rank_corr_hardval_test']:.2f} val {r['rank_corr_val_test']:.2f}")
    out[s] = row
json.dump(out, open(os.path.join(R, "e4_config_selection.json"), "w"), indent=1)
