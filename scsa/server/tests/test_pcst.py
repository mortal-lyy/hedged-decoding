# Sanity check for pcst_fast on the server. On the Windows machine the wheel returned degenerate output and could not
# be rebuilt (no MSVC); the G-Retriever baseline therefore used a networkx Steiner approximation. This test must pass
# before run_b2_gretriever.sh is trusted.
import numpy as np
from pcst_fast import pcst_fast

# path graph 0-1-2-3-4 plus a pendant 5 attached to 2; prizes on 0, 4 and a small one on 5
edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [2, 5]], dtype=np.int64)
prizes = np.array([10.0, 0.0, 0.0, 0.0, 10.0, 0.1])
costs = np.array([1.0, 1.0, 1.0, 1.0, 5.0])
v, e = pcst_fast(edges, prizes, costs, -1, 1, "gw", 0)
v, e = sorted(v.tolist()), sorted(e.tolist())
print("vertices", v, "edges", e)
assert v == [0, 1, 2, 3, 4], "expected the 0..4 path (pendant 5 costs more than its prize)"
assert e == [0, 1, 2, 3]
# a lone high-prize node far from everything must not drag in an expensive edge
costs2 = np.array([1.0, 1.0, 1.0, 100.0, 5.0])
v2, e2 = pcst_fast(edges, prizes, costs2, -1, 1, "gw", 0)
print("vertices", sorted(v2.tolist()), "edges", sorted(e2.tolist()))
assert 3 not in e2.tolist(), "edge of cost 100 must be pruned"
print("pcst_fast OK")
