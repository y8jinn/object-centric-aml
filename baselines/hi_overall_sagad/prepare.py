#!/usr/bin/env python3
"""Reproduce official SAGAD preprocessing on the frozen GraphSAGE graph."""
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, dgl
from scipy.sparse import csr_matrix

O = Path(__file__).resolve().parent
R = O.parents[1]
OFF = R / "outputs/amlworld_hi_overall_sagad_v1/official_sagad"
G = R / "outputs/amlworld_hi_overall_graphsage_v1"
sys.path.insert(0, str(OFF))
from model import precompute_Tx
from mrqsampler import select_topk_star_normft


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def choose(center, neighbors, norms):
    if not len(neighbors):
        return np.empty(0, dtype=np.int64)
    x = np.float32(norms[center])
    v = norms[neighbors]
    diff = x - v
    up = diff * diff
    down = v * v
    order = np.argsort(-(up / down), kind="stable")
    up = up[order]
    down = down[order] + np.float32(1e-12)
    best = np.float32(0)
    a = np.float32(0)
    b = x * x + np.float32(1e-12)
    k = 0
    for aa, bb in zip(up, down):
        if best < np.float32(aa / bb):
            a = np.float32(a + aa)
            b = np.float32(b + bb)
            best = np.float32(a / b)
            k += 1
        else:
            break
    return neighbors[order[:k]]


def main():
    assert not (O / "CONTRACT.json").exists()
    t = time.monotonic()
    torch.set_num_threads(4)
    structure = G / "HI-Small_graphsage_structure.pt"
    features = G / "HI-Small_graphsage_x_attributes.pt"
    mapping = G / "ACCOUNT_NODE_MAPPING.parquet"
    split = R / "outputs/external_inputs/FROZEN_SPLITS.parquet"
    inner = G / "INNER_SPLITS.parquet"
    d = pd.read_parquet(split).sort_values("account_id").reset_index(drop=True)
    m = pd.read_parquet(mapping)
    assert (
        len(d) == 396218
        and d.label.sum() == 5943
        and d.account_id.equals(m.account_id)
        and m.node_index.is_unique
    )
    gc = json.loads((G / "CONTRACT.json").read_text())
    for p in [structure, features]:
        assert sha(p) == gc["graph_sha256"][p.name]
    assert (
        sha(mapping) == gc["mapping_sha256"] and sha(inner) == gc["inner_split_sha256"]
    )
    assert sha(split) == gc["input_sha256"][str(split.relative_to(R))]
    raw = torch.load(structure, weights_only=False)
    e = raw["edge_index"]
    x = torch.tensor(torch.load(features, weights_only=False), dtype=torch.float32)
    n = x.shape[0]
    assert (n, x.shape[1]) == (515088, 14) and np.isfinite(x.numpy()).all()
    g = dgl.graph((torch.from_numpy(e[0]), torch.from_numpy(e[1])), num_nodes=n)
    g = dgl.add_self_loop(g)
    t0 = time.monotonic()
    tx = precompute_Tx(g, x, 5, conv_norm="none")
    filter_seconds = time.monotonic() - t0
    # Exact in-place mutation in official mrqsample after precompute_Tx: Tx[0] aliases x.
    x -= x.min(0, keepdim=True)[0]
    x /= x.max(0, keepdim=True)[0] + 1e-12
    assert tx[0].data_ptr() == x.data_ptr()
    norm = torch.norm(x, dim=1)
    norms = norm.numpy()
    assert (norms > 0).all() and np.isfinite(norms).all()
    adj = csr_matrix((np.ones(e.shape[1], np.uint8), (e[0], e[1])), shape=(n, n))
    adj.sort_indices()
    assert int(adj.nnz) == int(e.shape[1])
    indptr, indices = adj.indptr, adj.indices
    # Compare optimized per-node algorithm against the original Torch implementation.
    temp = dgl.remove_self_loop(g)
    temp.ndata["feature_normed"] = norm
    degree = np.diff(indptr)
    random = np.random.default_rng(20261125)
    sample = np.unique(
        np.concatenate(
            [
                random.choice(n, 5000, replace=False),
                np.argsort(degree)[-30:],
                np.flatnonzero(degree == 0)[:20],
                np.flatnonzero(degree == 1)[:50],
            ]
        )
    )
    st = time.monotonic()
    mismatches = []
    for i in sample:
        nb = indices[indptr[i] : indptr[i + 1]].astype(np.int64, copy=False)
        expected = select_topk_star_normft(temp, torch.from_numpy(nb.copy()), int(i))
        expected = np.asarray([int(v) for v in expected], dtype=np.int64)
        actual = choose(i, nb, norms)
        if not np.array_equal(expected, actual):
            mismatches.append(
                {
                    "node": int(i),
                    "degree": int(len(nb)),
                    "official": expected.tolist()[:30],
                    "optimized": actual.tolist()[:30],
                }
            )
            if len(mismatches) >= 20:
                break
    assert not mismatches, mismatches
    sanity_seconds = time.monotonic() - st
    print(
        "OFFICIAL_SAMPLER_SAMPLE_PASS",
        len(sample),
        "seconds",
        sanity_seconds,
        flush=True,
    )
    st = time.monotonic()
    src = np.empty(e.shape[1] + n, dtype=np.int64)
    dst = np.empty(e.shape[1] + n, dtype=np.int64)
    pos = 0
    for i in range(n):
        nb = indices[indptr[i] : indptr[i + 1]].astype(np.int64, copy=False)
        selected = choose(i, nb, norms)
        k = len(selected)
        src[pos : pos + k] = selected
        dst[pos : pos + k] = i
        pos += k
        src[pos] = i
        dst[pos] = i
        pos += 1
        if (i + 1) % 100000 == 0:
            print(
                "MRQ",
                i + 1,
                "of",
                n,
                "seconds",
                round(time.monotonic() - st, 1),
                flush=True,
            )
    src, dst = src[:pos], dst[:pos]
    mg = dgl.graph((torch.from_numpy(src), torch.from_numpy(dst)), num_nodes=n)
    nei = dgl.ops.copy_u_mean(mg, x)
    gate = torch.cat([x, nei], dim=1)
    assert torch.isfinite(gate).all() and all(torch.isfinite(v).all() for v in tx)
    torch.save({"Tx": tx, "gate": gate}, O / "PRECOMPUTED.pt")
    np.savez_compressed(O / "MRQ_EDGES.npz", source=src, target=dst)
    c = {
        "status": "PRETRAIN_FROZEN",
        "official_commit": "faddcbca117b475c8468e87a65c8428b616b694b",
        "population": len(d),
        "positive": int(d.label.sum()),
        "graph_nodes": n,
        "graph_directed_edges_without_self": int(e.shape[1]),
        "mrq_edges_with_self": pos,
        "raw_features": 14,
        "window": "same frozen GraphSAGE graph, 2022-09-01 warmup through 2022-09-18 16:19 exclusive",
        "graph": "GraphSAGE shared undirected simple edges; SAGAD adds self loops for Chebyshev graph and uses original 1-hop MRQ",
        "feature_transform": "no additional L1 normalization; fixed GraphSAGE 14 inputs. Official MRQ in-place column min-max mutates Tx[0] after precomputation while Tx[1:] retain prior values, and same mutated x drives fusion; preserved exactly",
        "mrq_implementation": "equivalent CSR per-node greedy ranking, validated against official select_topk_star_normft on seeded sample and degree extremes; no labels",
        "sampler_sample_count": len(sample),
        "sampler_sample_mismatches": len(mismatches),
        "sample_check_seconds": sanity_seconds,
        "filter_preprocessing_seconds": filter_seconds,
        "mrq_full_seconds": time.monotonic() - st,
        "prepare_total_seconds": time.monotonic() - t,
        "config": "T-Finance official n5 Chebyshev, hidden [32], gate layers 2, p=[0.8,1], lr=.01 wd=.0001, dropout=0, patience50, max epochs500; feat_trans no for same requested input",
        "training": "original weighted CE + frequency preference weighted BCE, full batch, 5 group folds and inner group validation; select validation AUROC as official",
        "source_sha256": {
            str(p.relative_to(R)): sha(p)
            for p in [
                structure,
                features,
                mapping,
                split,
                inner,
                OFF / "model.py",
                OFF / "mrqsampler.py",
                OFF / "semi_train.conf.yaml",
            ]
        },
        "precomputed_sha256": sha(O / "PRECOMPUTED.pt"),
        "mrq_edges_sha256": sha(O / "MRQ_EDGES.npz"),
    }
    (O / "CONTRACT.json").write_text(json.dumps(c, indent=2) + "\n")
    print("PREPARE_PASS", json.dumps(c), flush=True)


if __name__ == "__main__":
    main()
