"""E0: is the single-seed chain 'failure' real? Per structure class: gold-triple recall, answer recall, answer
connectivity (some answer reachable from every seed through the selected triples only) and reader EM (DeepSeek, Qwen).

python e0_chain_diag.py --pkl test.pkl --sel final2_s42_sel.pkl --k 50 --readers D=readerD_{st}_50_r1.json Q=readerQ_{st}_50.json
"""
import argparse, json, pickle
from collections import defaultdict, deque
import numpy as np
from assemble import evaluate
from structure_breakdown import struct_class


def ans_connected(rec, sel):
    adj = defaultdict(list)
    for i in sel:
        adj[int(rec["h"][i])].append(int(rec["t"][i])); adj[int(rec["t"][i])].append(int(rec["h"][i]))
    reach_all = None
    for s in rec["seed_ids"]:
        seen = {int(s)}; dq = deque([int(s)])
        while dq:
            u = dq.popleft()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v); dq.append(v)
        reach_all = seen if reach_all is None else (reach_all & seen)
    return float(any(a in reach_all for a in rec["answer_ids"])) if rec["answer_ids"] else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--sel", required=True); ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--strategies", nargs="+", default=["topk", "star", "ecd", "hhr"]); ap.add_argument("--readers", nargs="*", default=[])
    ap.add_argument("--runs-dir", default=r"D:\scsa_work\runs")
    args = ap.parse_args()
    recs = {r["id"]: r for r in pickle.load(open(args.pkl, "rb"))}; sels = pickle.load(open(args.sel, "rb"))
    readers = {}
    for spec in args.readers:
        name, pat = spec.split("=", 1)
        for st in args.strategies:
            try:
                readers[(name, st)] = {int(k): v["em"] for k, v in json.load(open(f"{args.runs_dir}\\{pat.format(st=st)}", encoding="utf-8")).items()}
            except FileNotFoundError:
                pass
    rows = defaultdict(lambda: defaultdict(list))
    for qid, d in sels.items():
        rec = recs[qid]
        if rec["gold_mask"].sum() == 0:
            continue
        c = struct_class(rec)
        for st in args.strategies:
            if (st, args.k) not in d:
                continue
            sel = d[(st, args.k)]; m = evaluate(rec, sel, args.k); ac = ans_connected(rec, sel)
            for cc in (c, "ALL"):
                rows[(cc, st)]["recall"].append(m["recall"]); rows[(cc, st)]["ansR"].append(m["ans_recall"] or 0.0)
                if ac is not None:
                    rows[(cc, st)]["ansConn"].append(ac)
                for (rn, rst), em in readers.items():
                    if rst == st and qid in em:
                        rows[(cc, st)][f"EM_{rn}"].append(float(em[qid]))
    classes = sorted({c for c, _ in rows if c != "ALL"}) + ["ALL"]
    metrics = ["recall", "ansR", "ansConn"] + sorted({k for v in rows.values() for k in v if k.startswith("EM_")})
    print(f"K={args.k}")
    for st in args.strategies:
        print(f"\n== strategy {st}")
        print(f"{'class':16s} {'n':>5s} " + " ".join(f"{m:>9s}" for m in metrics))
        for c in classes:
            r = rows.get((c, st))
            if not r:
                continue
            print(f"{c:16s} {len(r['recall']):5d} " + " ".join(f"{np.mean(r[m]):9.3f}" if r.get(m) else f"{'-':>9s}" for m in metrics))


if __name__ == "__main__":
    main()
