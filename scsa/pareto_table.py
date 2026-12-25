import json, glob, os
import numpy as np
R = r"D:\scsa_work\runs"
rows = []
for f in sorted(glob.glob(R + r"\reader_*.json")):
    d = json.load(open(f, encoding="utf-8")); v = list(d.values())
    if not v:
        continue
    em = np.mean([x["em"] for x in v]); tok = np.mean([x["tokens"] for x in v])
    ug = [x["em"] for x in v if "unseen_graph_type" in x["test_type"]]
    rows.append((os.path.basename(f), len(v), round(tok), round(em, 3), round(float(np.mean(ug)), 3) if ug else None))
rows.sort(key=lambda r: r[2])
print(f"{'file':40s} {'n':>5s} {'tokens':>7s} {'EM':>6s} {'EM_unseen_graph':>16s}")
for r in rows:
    print(f"{r[0]:40s} {r[1]:5d} {r[2]:7d} {r[3]:6.3f} {str(r[4]):>16s}")
