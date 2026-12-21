"""Full node-by-node comparison with the official 1-hop MRQ selection."""

import json, sys, time
from pathlib import Path
import dgl, numpy as np, torch
from scipy.sparse import csr_matrix

O = Path(__file__).resolve().parent
R = O.parents[1]
sys.path.insert(0, str(R / "outputs/amlworld_hi_overall_sagad_v1/official_sagad"))
from mrqsampler import select_topk_star_normft

torch.set_num_threads(4)
t = time.monotonic()
a = torch.load(
    R / "outputs/amlworld_hi_overall_graphsage_v1/HI-Small_graphsage_structure.pt",
    weights_only=False,
)
e = a["edge_index"]
x = torch.tensor(
    torch.load(
        R
        / "outputs/amlworld_hi_overall_graphsage_v1/HI-Small_graphsage_x_attributes.pt",
        weights_only=False,
    ),
    dtype=torch.float32,
)
n = len(x)
x -= x.min(0, keepdim=True)[0]
x /= x.max(0, keepdim=True)[0] + 1e-12
norm = torch.norm(x, dim=1)
g = dgl.graph((torch.from_numpy(e[0]), torch.from_numpy(e[1])), num_nodes=n)
g.ndata["feature_normed"] = norm
adj = csr_matrix((np.ones(e.shape[1], np.uint8), (e[0], e[1])), shape=(n, n))
adj.sort_indices()
v = np.load(O / "MRQ_EDGES.npz")
src = v["source"]
dst = v["target"]
counts = np.bincount(dst, minlength=n)
assert (counts >= 1).all() and np.all(dst[:-1] <= dst[1:])
offset = np.concatenate([[0], np.cumsum(counts)])
mismatch = []
for i in range(n):
    nb = adj.indices[adj.indptr[i] : adj.indptr[i + 1]].astype(np.int64, copy=False)
    expected = select_topk_star_normft(g, torch.from_numpy(nb.copy()), i)
    expect = np.asarray([int(a) for a in expected] + [i], dtype=np.int64)
    actual = src[offset[i] : offset[i + 1]]
    if not np.array_equal(expect, actual):
        mismatch.append(
            {
                "node": i,
                "expected": expect.tolist()[:30],
                "actual": actual.tolist()[:30],
            }
        )
        if len(mismatch) >= 20:
            break
    if (i + 1) % 100000 == 0:
        print("VERIFIED", i + 1, "seconds", round(time.monotonic() - t, 1), flush=True)
result = {
    "status": "PASS" if not mismatch else "FAIL",
    "nodes_checked": n if not mismatch else i + 1,
    "mismatches": mismatch,
    "seconds": time.monotonic() - t,
    "official_algorithm": "select_topk_star_normft plus self",
}
(O / "MRQ_FULL_VALIDATION.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result), flush=True)
assert not mismatch
