# -*- coding: utf-8 -*-
"""Collect every number the rewritten Sections 3-4 need into runs\\paper_numbers.json (final method = lhdL)."""
import json, os, re, numpy as np
R = r"D:\scsa_work\runs"; L = os.path.join(R, "lhd"); SEEDS = (42, 43, 44); KS = (25, 50, 100)
SPL = ("ALL", "in_distribution", "unseen_relation_type", "unseen_graph_type")
J = lambda p: json.load(open(p, encoding="utf-8"))
out = {}
def bs(name, s): p = os.path.join(L, f"metrics_{name}_s{s}.json"); return J(p)["by_split"] if os.path.exists(p) else None
# ---- GTSQA recall: 3-seed mean/std for references and methods
G = {}
for key in ("topk", "star", "ecd", "fixed", "vhd"):
    for sp in SPL:
        for K in KS:
            v = [bs("lhdL", s)[f"{K}|{sp}"][key] for s in SEEDS]; G[f"{key}|{K}|{sp}"] = [float(np.mean(v)), float(np.std(v)), v]
for name in ("lhdL", "lhdB", "lhdU", "lhd_e2", "pol_p1"):
    for sp in SPL:
        for K in KS:
            v = [bs(name, s)[f"{K}|{sp}"]["lhd"] for s in SEEDS if bs(name, s)]; G[f"{name}|{K}|{sp}"] = [float(np.mean(v)), float(np.std(v)), v]
for sp in SPL:
    for K in KS:
        v = [J(os.path.join(R, f"vhdS_gtsqa_s{s}_metrics.json"))["by_split"][f"{K}|{sp}"]["recall"] for s in SEEDS]; G[f"stack|{K}|{sp}"] = [float(np.mean(v)), float(np.std(v)), v]
        v = [J(os.path.join(R, f"e12_hybrid2_test_m{10 if K == 25 else 20}_s{s}.json"))[f"chain|{10 if K == 25 else 20}|1.0|{sp}"][str(K)] for s in SEEDS]; G[f"hybrid|{K}|{sp}"] = [float(np.mean(v)), float(np.std(v)), v]
out["gtsqa"] = G
# ---- paired CIs (seed 42) and seed-wise mean differences for lhdL vs fixed / vhd / star / ecd
ci = {}
for b in ("fixed", "vhd", "star", "ecd"):
    for K in KS:
        for sp in ("ALL", "unseen_graph_type"):
            d42 = bs("lhdL", 42)[f"{K}|{sp}"][f"lhd-{b}"]; ci[f"lhdL-{b}|{K}|{sp}|s42"] = d42
            ci[f"lhdL-{b}|{K}|{sp}|mean"] = float(np.mean([bs("lhdL", s)[f"{K}|{sp}"][f"lhd-{b}"][0] for s in SEEDS]))
            ci[f"lhdL-{b}|{K}|{sp}|per_seed"] = [bs("lhdL", s)[f"{K}|{sp}"][f"lhd-{b}"] for s in SEEDS]
out["ci"] = ci
# ---- class breakdown seed 42 (lhdL metrics by_class) + VHD by class from extras
bc = bs("lhdL", 42) and J(os.path.join(L, "metrics_lhdL_s42.json"))["by_class"]
X = J(os.path.join(R, "vhd_paper_extras.json"))
cls = {}
for c in ("1seed_d1", "1seed_chain_d2", "1seed_chain_d3", "2seed_maxd1", "2seed_maxd2", "3+seed"):
    row = bc[f"50|{c}"]; cls[c] = {"n": row["n"], "topk": row["topk"], "star": row["star"], "ecd": row["ecd"], "fixed": row["fixed"], "vhd": row["vhd"], "lhd": row["lhd"], "lhdB": J(os.path.join(L, "metrics_lhdB_s42.json"))["by_class"][f"50|{c}"]["lhd"]}
out["class"] = cls
# ---- ablation (seed 42)
ab = {}
for n in ("lhdL", "aL_norank", "aL_baseset", "lhdB", "aL_eps0", "aL_eps03", "aL_notemp", "lhdU", "f_triple", "pol_p1", "lhd_e2", "bB_n1400", "bB_recall"):
    m = bs(n, 42)
    if m: ab[n] = {"all": [m[f"{K}|ALL"]["lhd"] for K in KS], "unseen": [m[f"{K}|unseen_graph_type"]["lhd"] for K in KS], "d_fixed50": m["50|ALL"]["lhd-fixed"], "d_vhd50": m["50|ALL"]["lhd-vhd"]}
out["ablation"] = ab
# ---- CWQ
C = {}
for key in ("topk", "star", "ecd", "fixed", "vhd"):
    for K in KS:
        v = [bs("lhdL_cwq", s)[f"{K}|ALL"][key] for s in SEEDS]; C[f"{key}|{K}"] = [float(np.mean(v)), float(np.std(v)), v]
for name in ("lhdL_cwq", "lhdB_cwq", "lhdU_cwq"):
    for K in KS:
        v = [bs(name, s)[f"{K}|ALL"]["lhd"] for s in SEEDS if bs(name, s)]; C[f"{name}|{K}"] = [float(np.mean(v)), float(np.std(v)), v]
for K, m in ((25, 5), (50, 10), (100, 20)):
    v = [J(os.path.join(R, f"c1_hybrid_cwq_m{m}_s{s}.json"))[f"chain|{m}|1.0|ALL"][str(K)] for s in SEEDS]; C[f"hybrid|{K}"] = [float(np.mean(v)), float(np.std(v)), v]
for b in ("fixed", "vhd", "star"):
    for K in KS:
        C[f"lhdL-{b}|{K}|per_seed"] = [bs("lhdL_cwq", s)[f"{K}|ALL"][f"lhd-{b}"] for s in SEEDS]
out["cwq"] = C
# ---- std metrics (full test Hit/F1) parsed from logs
def std_from_log(path, n_total):
    raw = open(path, "rb").read(); text = raw.decode("utf-16") if raw[:2] == b"\xff\xfe" else raw.decode("utf-8", errors="ignore")
    o = {}
    for line in text.splitlines():
        f = line.split()
        if len(f) >= 7 and f[1] == str(n_total) and re.match(r"^[a-zA-Z]+$", f[0]): o[f[0]] = {"hit": float(f[3]), "f1": float(f[4]), "hit_in": float(f[5]), "hit_out": float(f[6])}
    return o
out["std_cwq"] = std_from_log(r"D:\scsa_work\m2_log.txt", 3531)
out["std_webqsp"] = std_from_log(r"D:\scsa_work\m3_log.txt", 1639)
# ---- WebQSP recall
W = bs("lhdL_webqsp", 42); out["webqsp"] = {f"{key}|{K}": W[f"{K}|ALL"][key] for key in ("topk", "star", "ecd", "fixed", "vhd", "lhd") for K in KS}
out["webqsp"]["lhdB|50"] = bs("lhdB_webqsp", 42)["50|ALL"]["lhd"]
# ---- readers
def em(n):
    p = os.path.join(R, n + ".json")
    if not os.path.exists(p): return None
    d = J(p)
    if any(v.get("error") for v in d.values()): return None
    return [float(np.mean([str(v["em"]) == "True" for v in d.values()])), float(np.mean([float(v.get("tokens", 0)) for v in d.values()]))]
RD = {}
for K in (25, 50):
    for name, pat in (("lhdL", "readerD_lhdL_{K}_s{s}"), ("lhdB", "readerD_lhdB_{K}_s{s}"), ("lhdU", "readerD_lhdU_{K}_s{s}"), ("stack", "readerD_vhdS_{K}_s{s}")):
        v = [em(pat.format(K=K, s=s)) for s in SEEDS]; v = [x for x in v if x]
        RD[f"{name}|{K}"] = [float(np.mean([x[0] for x in v])), float(np.std([x[0] for x in v])), float(np.mean([x[1] for x in v])), len(v)]
    v = [em(f"readerD_hyb_{K}_r1"), em(f"readerD_hyb_{K}_s43"), em(f"readerD_hyb_{K}_s44")]; RD[f"hybrid|{K}"] = [float(np.mean([x[0] for x in v])), float(np.std([x[0] for x in v])), float(np.mean([x[1] for x in v])), 3]
for n in ("readerD_topk_25_r1", "readerD_topk_50_r1", "readerD_star_25_r1", "readerD_star_50_r1", "readerD_star_100_r1", "readerD_ecd_25_r1", "readerD_ecd_50_r1", "readerD_vhd3_25_r1", "readerD_vhd3_50_r1", "readerD_lhdL_25_s42", "readerD_lhdL_50_s42", "readerD_vhdS_25_s42", "readerD_vhdS_50_s42",
          "readerQ_topk_25", "readerQ_topk_50", "readerQ_star_25", "readerQ_star_50", "readerQ_vhd3_25", "readerQ_vhd3_50", "readerQ_lhdL_25", "readerQ_lhdL_50", "readerQ_vhdS_25", "readerQ_vhdS_50", "readerQ_lhdB_25", "readerQ_lhdB_50",
          "reader_cwq_lhdL_50", "reader_cwq_star_50", "reader_cwq_vhd3_50", "reader_cwq_topk_50", "readerQ_cwq_star_50", "readerQ_cwq_topk_50"):
    RD[n] = em(n)
# in-graph CWQ EM for DeepSeek runs restricted to Qwen ids
keep = set(J(os.path.join(R, "readerQ_cwq_topk_50.json")))
for n in ("reader_cwq_lhdL_50", "reader_cwq_star_50", "reader_cwq_vhd3_50", "reader_cwq_topk_50"):
    d = {k: v for k, v in J(os.path.join(R, n + ".json")).items() if k in keep}; RD[n + "|ingraph"] = float(np.mean([str(v["em"]) == "True" for v in d.values()]))
out["readers"] = RD
rng = np.random.default_rng(0)
def emci(a, b):
    A, B = J(os.path.join(R, a + ".json")), J(os.path.join(R, b + ".json")); ids = sorted(set(A) & set(B))
    d = np.array([float(str(A[i]["em"]) == "True") - float(str(B[i]["em"]) == "True") for i in ids]); boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
    return [float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
out["em_ci"] = {f"{a}-{b}": emci(a, b) for a, b in (("readerD_lhdL_50_s42", "readerD_star_50_r1"), ("readerD_lhdL_50_s42", "readerD_vhd3_50_r1"), ("readerD_lhdL_25_s42", "readerD_vhd3_25_r1"), ("readerD_lhdL_25_s42", "readerD_star_100_r1"), ("readerD_lhdL_25_s42", "readerD_topk_50_r1"),
                                                   ("readerD_vhdS_50_s42", "readerD_vhd3_50_r1"), ("readerD_vhdS_25_s42", "readerD_vhd3_25_r1"), ("readerD_vhdS_50_s42", "readerD_lhdL_50_s42"), ("readerQ_lhdL_50", "readerQ_star_50"), ("readerQ_lhdL_50", "readerQ_vhd3_50"), ("readerQ_vhdS_50", "readerQ_vhd3_50"),
                                                   ("readerD_star_50_r1", "readerD_topk_50_r1"), ("readerD_vhd3_50_r1", "readerD_star_50_r1"), ("readerD_lhdB_50_s42", "readerD_lhdL_50_s42"), ("reader_cwq_lhdL_50", "reader_cwq_star_50"), ("reader_cwq_lhdL_50", "reader_cwq_topk_50"))}
# ---- transfer (D4), config selection (E4), timing (H1), stacking diagnostics, Qwen verifier, LLM rerank, E12 scorer negative
out["d4"] = J(os.path.join(R, "d4_transfer_final_s42.json")); out["e4"] = J(os.path.join(R, "e4_config_selection.json")); out["h1"] = J(os.path.join(R, "h1_timing_s42.json"))
out["stack_diag"] = {s: J(os.path.join(R, f"vhdS_gtsqa_s{s}_metrics.json"))["llm"] for s in SEEDS}
out["stack2"] = J(os.path.join(R, "vhdS2_gtsqa_s42_metrics.json"))
out["qwen_verifier"] = J(os.path.join(R, "vhdQ_gtsqa_s42_metrics.json"))
out["llmrr"] = J(os.path.join(R, "llmrr_gtsqa_s42_metrics.json"))
out["e12_diag"] = J(os.path.join(R, "e12_diag_s42.json"))
out["e12_decoders"] = {n: J(os.path.join(R, f))["50|ALL"] for n, f in (("base", "final2_s42_metrics.json"), ("ctrl2", "final_ctrl2_s42_metrics.json"), ("chain", "final_chain_s42_metrics.json"))}
out["e12_decoders_25"] = {n: J(os.path.join(R, f))["25|ALL"] for n, f in (("base", "final2_s42_metrics.json"), ("ctrl2", "final_ctrl2_s42_metrics.json"), ("chain", "final_chain_s42_metrics.json"))}
out["vhd_verify"] = J(os.path.join(R, "e11_summary.json"))["gtsqa"]["verify"]
out["oracle"] = J(os.path.join(R, "lhd_oracle_s42.json"))["summary"]
json.dump(out, open(os.path.join(R, "paper_numbers.json"), "w"), indent=1)
print("gtsqa lhdL", [round(G[f"lhdL|{K}|ALL"][0], 3) for K in KS], "readers lhdL", RD["lhdL|25"][:2], RD["lhdL|50"][:2], "std_cwq keys", list(out["std_cwq"]), "std_webqsp", list(out["std_webqsp"]))
