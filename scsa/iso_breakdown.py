import pickle, collections, sys
import numpy as np
sys.path.insert(0, r"C:\Users\user\scsa")
from assemble import evaluate

K = int(sys.argv[1]) if len(sys.argv) > 1 else 50
recs = {r["id"]: r for r in pickle.load(open(r"D:\scsa_work\data\proc\test.pkl", "rb"))}
sel = pickle.load(open(r"D:\scsa_work\runs\sel_merged_s42.pkl", "rb"))
names = ["topk", "scsa_prior", "hhr", "gnnrag_fill"]
by = collections.defaultdict(lambda: collections.defaultdict(list))
for qid, d in sel.items():
    r = recs[qid]
    if r["gold_mask"].sum() == 0:
        continue
    key = (r["graph_isomorphism"], r["test_type"][0] if r["test_type"] else "na")
    for name in names:
        if (name, K) in d:
            by[key][name].append(evaluate(r, d[(name, K)], K)["recall"])
print(f"{'iso':16s} {'type':22s} {'n':>4s}  " + "  ".join(f"{n:>11s}" for n in names))
for (iso, tt), m in sorted(by.items(), key=lambda kv: -len(kv[1]["topk"])):
    print(f"{iso:16s} {tt:22s} {len(m['topk']):4d}  " + "  ".join(f"{np.mean(m[n]):11.3f}" if m[n] else f"{'-':>11s}" for n in names))
