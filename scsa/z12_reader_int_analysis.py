# -*- coding: utf-8 -*-
"""V3.8 analysis: position and template effects on the reader intervention grid.

Reads D:\scsa_work\runs\ext\reader_int\rr_<src>_<tpl>_<order>.json, pairs questions,
and reports EM differences with bootstrap CIs, overall and on questions whose answer chain
is actually present in the fixed evidence (chain_mode != none).
"""
import glob, json, os
import numpy as np

D = r"D:\scsa_work\runs\ext\reader_int"
RNG = np.random.default_rng(0)
ORD = ("orig", "start", "middle", "end")
TPL = ("triples", "paths", "nl")


def load(src, tpl, order):
    p = os.path.join(D, f"rr_{src}_{tpl}_{order}.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding="utf-8"))


def ems(d, ids):
    return np.array([1.0 if d[i]["em"] else 0.0 for i in ids])


def boot_diff(a, b, n=3000):
    diff = np.asarray(a) - np.asarray(b)
    if len(diff) == 0:
        return float("nan"), float("nan"), float("nan")
    bs = np.array([diff[RNG.integers(0, len(diff), len(diff))].mean() for _ in range(n)])
    return float(diff.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    base = load("lhd", "triples", "orig")
    ids_all = sorted(base)
    chain_ok = [i for i in ids_all if base[i]["chain_mode"] != "none"]
    print(f"questions={len(ids_all)} chain_present={len(chain_ok)} ({len(chain_ok)/len(ids_all):.1%})")
    out = {"n": len(ids_all), "n_chain": len(chain_ok), "cells": {}, "pos_vs_orig": {}, "tpl_vs_triples": {}, "topk": {}}

    print("\n== EM per cell (all / chain-present)")
    for src, tpls in (("lhd", TPL), ("topk", ("triples",))):
        for tpl in tpls:
            for o in ORD:
                d = load(src, tpl, o)
                if d is None:
                    continue
                e_all = float(ems(d, [i for i in ids_all if i in d]).mean())
                e_ch = float(ems(d, [i for i in chain_ok if i in d]).mean())
                out["cells"][f"{src}|{tpl}|{o}"] = dict(em_all=e_all, em_chain=e_ch)
                print(f"{src}|{tpl}|{o:7s} EM all={e_all:.4f} chain={e_ch:.4f}")

    print("\n== position effect vs orig (same template), chain-present subset")
    for src, tpls in (("lhd", TPL), ("topk", ("triples",))):
        for tpl in tpls:
            d0 = load(src, tpl, "orig")
            if d0 is None:
                continue
            for o in ("start", "middle", "end"):
                d = load(src, tpl, o)
                if d is None:
                    continue
                both = [i for i in chain_ok if i in d0 and i in d and d0[i]["chain_mode"] != "none"]
                m, lo, hi = boot_diff(ems(d, both), ems(d0, both))
                out["pos_vs_orig"][f"{src}|{tpl}|{o}"] = dict(diff=m, lo=lo, hi=hi, n=len(both))
                print(f"{src}|{tpl:7s}|{o:6s} vs orig {m:+.4f} [{lo:+.4f},{hi:+.4f}] n={len(both)}")

    print("\n== template effect at fixed order, chain-present subset")
    for o in ORD:
        d_tr = load("lhd", "triples", o)
        if d_tr is None:
            continue
        for tpl in ("paths", "nl"):
            d = load("lhd", tpl, o)
            if d is None:
                continue
            both = [i for i in chain_ok if i in d_tr and i in d]
            m, lo, hi = boot_diff(ems(d, both), ems(d_tr, both))
            out["tpl_vs_triples"][f"{o}|{tpl}"] = dict(diff=m, lo=lo, hi=hi, n=len(both))
            print(f"{tpl:5s} vs triples at {o:6s} {m:+.4f} [{lo:+.4f},{hi:+.4f}] n={len(both)}")

    print("\n== position spread (max-min over orders), per template")
    for src, tpls in (("lhd", TPL), ("topk", ("triples",))):
        for tpl in tpls:
            vals = [out["cells"].get(f"{src}|{tpl}|{o}", {}).get("em_chain") for o in ORD]
            vals = [v for v in vals if v is not None]
            if vals:
                print(f"{src}|{tpl:7s} spread={max(vals)-min(vals):.4f}  range={min(vals):.3f}..{max(vals):.3f}")

    print("\n== by test type, triples orig vs start")
    agg = {}
    for o in ("orig", "start"):
        d = load("lhd", "triples", o)
        if d is None:
            continue
        by = {}
        for i, v in d.items():
            for tt in list(v["test_type"]) + ["ALL"]:
                by.setdefault(tt, []).append(1.0 if v["em"] else 0.0)
        agg[o] = {k: float(np.mean(v)) for k, v in by.items()}
    for tt in sorted(set(agg.get("orig", {})) | set(agg.get("start", {}))):
        print(f"{tt:22s} orig={agg['orig'].get(tt, float('nan')):.3f} start={agg['start'].get(tt, float('nan')):.3f}")
    out["by_type"] = agg

    json.dump(out, open(os.path.join(D, "analysis.json"), "w"), indent=1)
    print("\nsaved", os.path.join(D, "analysis.json"))


if __name__ == "__main__":
    main()
