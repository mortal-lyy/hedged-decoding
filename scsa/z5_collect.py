# -*- coding: utf-8 -*-
"""V5.1: master aggregation of all ext outputs into one table for the decision pass.

Collects the headline numbers per analysis family (A-claims) with the file they come from, so every claimed number
can be traced to an artifact. Writes z5_master.json and prints a compact summary.
"""
import glob, json, os
import numpy as np

X = r"D:\scsa_work\runs\ext"


def load(p):
    try: return json.load(open(p))
    except Exception: return None


def collect():
    out = {"files": sorted(os.path.basename(p) for p in glob.glob(os.path.join(X, "*.json")))}
    # claim 1: proposition + bound
    rows = {}
    for f in glob.glob(os.path.join(X, "p1_lhd*_s4*.json")):
        d = load(f); bs = d.get("by_split", {})
        r = bs.get("lhd|50|ALL")
        if r: rows[os.path.basename(f)[3:-5]] = dict(viol=d.get("proposition_violations"), F=r["F"], P_gold=r["P_gold"], gold_full=r["gold_full"], recall=r["recall"])
    out["claim1_bound"] = rows
    # claim 2: linear vs submodular
    rows = {}
    for f in glob.glob(os.path.join(X, "p2_lhd*_s4*.json")):
        bs = (load(f) or {}).get("by_split", {})
        rows[os.path.basename(f)[3:-5]] = {st: round(bs[f"{st}|50|ALL"]["recall"], 4) for st in ("linear", "submod", "topk") if f"{st}|50|ALL" in bs}
    out["claim2_linear_vs_submod"] = rows
    # claim 3: budget value
    rows = {}
    for f in glob.glob(os.path.join(X, "p4_lhd*_s4*.json")):
        e = (load(f) or {}).get("equiv_budget", {})
        rows[os.path.basename(f)[3:-5]] = dict(p50=e.get("p50_topk_K"), never=e.get("frac_topk_never_reaches"))
    out["claim3_budget"] = rows
    # claim 4: bottleneck decomposition
    rows = {}
    for f in glob.glob(os.path.join(X, "p5_lhd*_s4*.json")):
        d = (load(f) or {}).get("50")
        if d: rows[os.path.basename(f)[3:-5]] = dict(ans_err=d["ans_err"], alloc_err=d["alloc_err"], ans_in_hyp=d["ans_hit"])
    out["claim4_decomposition"] = rows
    tax = {}
    for f in glob.glob(os.path.join(X, "p13_failure_*.json")):
        d = load(f)
        if d: tax[os.path.basename(f)] = dict(shares=d.get("shares"), n=d.get("n"))
    out["claim4b_taxonomy"] = tax
    # claim 5: mechanism
    rows = {}
    for f in glob.glob(os.path.join(X, "p3_lhd[ULB]*_s4*.json")):
        bs = (load(f) or {}).get("by_split", {})
        rows[os.path.basename(f)[3:-5]] = {k.split("|")[0]: round(v["recall"], 4) for k, v in bs.items() if k.endswith("|50|ALL") and "recall" in v}
    out["claim5_weights"] = rows
    rows = {}
    for f in glob.glob(os.path.join(X, "p3b_lhd[ULB]*_s4*.json")):
        bs = (load(f) or {}).get("by_split", {})
        rows[os.path.basename(f)[3:-5]] = {k.split("|")[0]: round(v["recall"], 4) for k, v in bs.items() if k.endswith("|50|ALL")}
    out["claim5b_fixed"] = rows
    # claim 6: robustness
    rob = {}
    for f in glob.glob(os.path.join(X, "p8_degrade_*.json")):
        d = load(f) or {}
        rob[os.path.basename(f)] = {N: dict(gold_kept=v.get("gold_kept"), lhd50=v.get("50", {}).get("lhd_abs"), topk50=v.get("50", {}).get("topk_abs")) for N, v in d.items() if isinstance(v, dict)}
    out["claim6_degrade"] = rob
    noise = {}
    for f in glob.glob(os.path.join(X, "p9_noise_*.json")):
        d = load(f) or {}
        noise[os.path.basename(f)] = {p: dict(lhd=v.get("50", {}).get("lhd"), topk=v.get("50", {}).get("topk")) for p, v in d.items() if isinstance(v, dict)}
    out["claim6b_noise"] = noise
    # claim 7: latency
    lat = {}
    for f in glob.glob(os.path.join(X, "p11_latency_*.json")):
        d = load(f) or {}
        lat[os.path.basename(f)] = dict(shares=d.get("shares"), build=d.get("build_ms", {}).get("mean"), forward=d.get("forward_ms", {}).get("mean"), select=d.get("select_ms", {}).get("mean"), by_size=d.get("build_by_graph_size"))
    out["claim7_latency"] = lat
    # claim 8: transfer
    tr = {}
    for f in glob.glob(os.path.join(X, "p6_*.json")):
        d = load(f) or {}
        k50 = {k: round(v["recall"], 4) for k, v in d.items() if isinstance(v, dict) and k.endswith("|50")}
        if k50: tr[os.path.basename(f)] = k50
    out["claim8_transfer"] = tr
    # claim 9: ensemble
    ens = {}
    for f in glob.glob(os.path.join(X, "p15_ensemble_*.json")):
        d = load(f) or {}
        m = d.get("metrics", {})
        ens[os.path.basename(f)] = {k: m[k]["r"] for k in m if k.endswith("|50")}
    out["claim9_ensemble"] = ens
    # claim 10: pareto frontier
    par = load(os.path.join(X, "p12_pareto.json")) or {}
    out["claim10_pareto_frontier"] = par.get("frontier")
    # sensitivity
    out["sens"] = {
        "eps_val": {os.path.basename(f): load(f) for f in glob.glob(os.path.join(X, "p10_epsval_*.json"))},
        "eps_test": {os.path.basename(f): load(f) for f in glob.glob(os.path.join(X, "p10_eps_lhdU_s42.json"))},
        "m": {os.path.basename(f): load(f) for f in glob.glob(os.path.join(X, "p10_m_*.json"))},
    }
    return out


def main():
    out = collect()
    p = os.path.join(X, "z5_master.json")
    json.dump(out, open(p, "w"), indent=1)
    print("sections:", ", ".join(k for k in out if k != "files"))
    print("files collected:", len(out["files"]))
    print("saved", p)


if __name__ == "__main__":
    main()
