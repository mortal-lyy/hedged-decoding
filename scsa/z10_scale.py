# -*- coding: utf-8 -*-
"""V3.7: local scale extrapolation from the per-question latency points.

Fits build / forward / select time against graph size (edges), reports R^2 and slopes, and extrapolates to
1e5, 5e5 and 1e6 edges. The extrapolation assumes the per-edge work stays constant; it is an ordering estimate for the
server-scale experiments, not a measurement.

python z10_scale.py --latency D:/scsa_work/runs/ext/p11_latency_lhdU_s42.json
"""
import argparse, json
import numpy as np


def fit(x, y):
    A = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    ss_res = float(((y - pred) ** 2).sum()); ss_tot = float(((y - y.mean()) ** 2).sum())
    return float(coef[0]), float(coef[1]), (1 - ss_res / ss_tot if ss_tot > 0 else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latency", default=r"D:\scsa_work\runs\ext\p11_latency_lhdU_s42.json")
    ap.add_argument("--out", default=r"D:\scsa_work\runs\ext\z10_scale.json")
    args = ap.parse_args()
    d = json.load(open(args.latency))
    raw = d["raw"]
    x = np.asarray(raw["edges"], dtype=float)
    res = {}
    for st in ("build_ms", "forward_ms", "select_ms"):
        y = np.asarray(raw[st], dtype=float)
        a, b, r2 = fit(x, y)
        ext = {f"{int(E):d}": float(a * E + b) for E in (1e5, 5e5, 1e6)}
        res[st] = dict(edges_slope_ms_per_edge=a, intercept_ms=b, r2=r2, at=ext)
        print(f"{st:10s} slope={a*1e3:.4f} us/edge  intercept={b:.2f} ms  R2={r2:.3f}  "
              f"1e5={ext['100000']:.0f} ms  5e5={ext['500000']:.0f} ms  1e6={ext['1000000']:.0f} ms")
    # share of build time that a 1e6-edge graph would take vs current median graph (~1.8e4 edges)
    b = res["build_ms"]
    print(f"\nbuild at median graph ({np.median(x):.0f} edges) = {b['edges_slope_ms_per_edge']*np.median(x)+b['intercept_ms']:.0f} ms")
    # power-law fit for build: log t = a log E + c. Captures the superlinear tail the linear fit misses.
    lx = np.log(x + 1.0); ly = np.log(np.asarray(raw["build_ms"], dtype=float) + 1.0)
    a2, c2, r22 = fit(lx, ly)
    pl = {f"{int(E):d}": float(np.exp(a2 * np.log(E) + c2)) for E in (1e5, 5e5, 1e6)}
    print(f"build power law: t ~ E^{a2:.2f}  R2(log)={r22:.3f}  1e5={pl['100000']:.0f} ms  5e5={pl['500000']:.0f} ms  1e6={pl['1000000']:.0f} ms")
    res["build_ms"]["power_law"] = dict(exponent=a2, r2_log=r22, at=pl)
    json.dump(dict(n=len(x), fit=res, note="linear fit per stage; extrapolation assumes constant per-edge cost"), open(args.out, "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
