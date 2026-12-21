#!/usr/bin/env python3
"""Run official GARG-AML undirected full Boost on frozen HI Overall folds."""
import gc, hashlib, json, os, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score
from multiprocessing import get_context

R = Path(__file__).resolve().parents[2]
O = Path(__file__).resolve().parent
OFF = R / "outputs/amlworld_hi_overall_gargaml_comparison_v1/official_gargaml"
H = R / "outputs/external_inputs"
GRAPH = O / "GRAPH_INPUT_LABEL_FREE.csv"
SEED = 1997
sys.path.insert(0, str(OFF))
from src.data.graph_construction import construct_IBM_graph
from src.utils.graph_processing import reduce_graph
from src.methods.GARGAML import GARG_AML_node_undirected_measures
from src.methods.gargaml_scores import calculate_score_undirected
from src.methods.utils.neighbourhood_functions import (
    summaries_neighbourhoors_node,
    degree_neighbours_node,
)
from src.utils.features import feature_columns
from src.utils.evaluation import model_scores
import networkx as nx
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.base import clone

COLS = feature_columns("full", False)
assert COLS == [
    "GARGAML",
    "GARGAML_min",
    "GARGAML_max",
    "GARGAML_mean",
    "GARGAML_std",
    "degree",
    "degree_min",
    "degree_max",
    "degree_mean",
    "degree_std",
]


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def save(p, x):
    p.write_text(json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def verify():
    p = H / "FROZEN_SPLITS.parquet"
    h = json.loads((H / "INPUTS.json").read_text())["sha256"]
    assert sha(p) == h[str(p.relative_to(R))]
    split = pd.read_parquet(p)
    assert (
        len(split) == 396218
        and split.account_id.is_unique
        and split.label.sum() == 5943
    )
    assert split.groupby("overall_group").fold.nunique().max() == 1
    return split


def prepare():
    assert not (O / "CONTRACT.json").exists()
    split = verify()
    meta = json.loads((O.parent / "external_inputs/INPUTS.json").read_text())
    n = meta["rows"]
    raw = R / "data/amlworld/HI-Small_Trans.csv"
    assert sha(GRAPH) == meta["sha256"][str(GRAPH.relative_to(R))]
    overlap = len(set(split.account_id).intersection(meta["duplicates"]))
    assert overlap == 8
    contract = {
        "status": "PREPARED_BEFORE_GARG_FIT",
        "method": "official undirected full weighted_average score, Louvain resolution 10 seed 1997, GradientBoostingClassifier(min_samples_leaf=10, random_state=1997), same existing folds",
        "official_commit": "efbcb017f02cf6c9b31020294af314048bb2246a",
        "official_repo": "https://github.com/B-Deprez/GARG-AML",
        "graph_window": "2022-09-01 00:00 inclusive to 2022-09-18 16:19 exclusive; warmup included; target labels begin 2022-09-02",
        "graph_columns": ["Account", "Account.1"],
        "graph_source_rows": n,
        "node_identity": "Normalized Bank:Account endpoints, both directions",
        "master_duplicate_account_numbers": len(meta["duplicates"]) // 2,
        "evaluated_accounts_with_master_duplicate_number": overlap,
        "features": COLS,
        "empty_account_sentinel": -2,
        "fold_source": str((H / "FROZEN_SPLITS.parquet").relative_to(R)),
        "account_id_tiebreak": "score descending then qualified account_id ascending",
        "labels_used_for_graph_or_features": False,
        "sha256": {
            str(p.relative_to(R)): sha(p)
            for p in [
                raw,
                H / "FROZEN_SPLITS.parquet",
                H / "INPUTS.json",
                GRAPH,
                OFF / "scripts/gargaml_undirected.py",
                OFF / "scripts/gargaml_tree.py",
                OFF / "src/methods/GARGAML.py",
                OFF / "src/utils/graph_processing.py",
                Path(__file__),
            ]
        },
    }
    save(O / "CONTRACT.json", contract)
    print("PREPARED", n, "resolved evaluation collisions", overlap, flush=True)


def frozen():
    d = json.loads((O / "CONTRACT.json").read_text())
    for n, h in d["sha256"].items():
        assert sha(R / n) == h, n
    return d


G = None


def init(g):
    global G
    G = g


def measure(node):
    x = GARG_AML_node_undirected_measures(node, G, include_size=True)
    return (node, *x)


def feature_stage():
    d = frozen()
    split = verify()
    assert not (O / "GARG_FULL_FEATURES.parquet").exists()
    t = time.monotonic()
    g = construct_IBM_graph(path=str(GRAPH), directed=False)
    print(
        "GRAPH",
        g.number_of_nodes(),
        g.number_of_edges(),
        round(time.monotonic() - t, 2),
        flush=True,
    )
    meta = json.loads((O.parent / "external_inputs/INPUTS.json").read_text())
    assert (
        len(g) == 515088
        and set(split.account_id) <= set(g)
        and set(meta["duplicates"]) <= set(g)
    )
    assert all(g.has_edge(*p) for p in meta["true_edges"]) and not any(
        g.has_edge(*p) for p in meta["false_edges"]
    )
    print("VERIFIED all collision pairs and graph nodes", flush=True)
    reduced = reduce_graph(g, resolution=10)
    before = g.number_of_edges()
    del g
    gc.collect()
    nodes = list(reduced.nodes)
    print(
        "LOUVAIN",
        len(nodes),
        reduced.number_of_edges(),
        round(time.monotonic() - t, 2),
        flush=True,
    )
    with (O / "REDUCED_GRAPH.pkl").open("xb") as f:
        pickle.dump(reduced, f, protocol=5)
    measures = O / "MEASURES.parquet"
    assert not measures.exists()
    schema = pa.schema(
        [("node", pa.string())]
        + [
            (x, pa.float64())
            for x in [
                "measure_1",
                "measure_2",
                "measure_3",
                "size_1",
                "size_2",
                "size_3",
            ]
        ]
    )
    w = pq.ParquetWriter(measures, schema)
    batch = []
    rows = 0
    with get_context("fork").Pool(
        processes=8, initializer=init, initargs=(reduced,)
    ) as pool:
        for row in pool.imap(measure, nodes, chunksize=32):
            batch.append(row)
            rows += 1
            if len(batch) >= 5000:
                w.write_table(
                    pa.Table.from_pylist(
                        [dict(zip(schema.names, x)) for x in batch], schema=schema
                    )
                )
                batch = []
            if rows % 10000 == 0:
                print(
                    "MEASURES",
                    rows,
                    "/",
                    len(nodes),
                    "seconds",
                    round(time.monotonic() - t, 1),
                    flush=True,
                )
    if batch:
        w.write_table(
            pa.Table.from_pylist(
                [dict(zip(schema.names, x)) for x in batch], schema=schema
            )
        )
    w.close()
    assert rows == len(nodes)
    data = pd.read_parquet(measures)
    assert data.node.is_unique and len(data) == len(nodes)
    m = data.set_index("node")
    raw = {
        n: calculate_score_undirected(row, "weighted_average")
        for n, row in m.iterrows()
    }
    degree = dict(reduced.degree())
    result = []
    for j, node in enumerate(nodes):
        nei = list(reduced[node])
        sv = [raw[x] for x in nei]
        dv = [degree[x] for x in nei]
        s = (
            (
                float(np.min(sv)),
                float(np.mean(sv)),
                float(np.max(sv)),
                float(np.std(sv)),
            )
            if sv
            else (0.0, 0.0, 0.0, 0.0)
        )
        q = (
            (
                float(np.min(dv)),
                float(np.mean(dv)),
                float(np.max(dv)),
                float(np.std(dv)),
            )
            if dv
            else (0.0, 0.0, 0.0, 0.0)
        )
        if j < 500:
            assert np.allclose(
                s, summaries_neighbourhoors_node(node, reduced, raw), rtol=0, atol=1e-14
            )
            assert np.allclose(
                q, degree_neighbours_node(node, reduced, degree), rtol=0, atol=1e-14
            )
        result.append(
            (
                node,
                raw[node],
                s[0],
                s[2],
                s[1],
                s[3],
                degree[node],
                q[0],
                q[2],
                q[1],
                q[3],
            )
        )
        if (j + 1) % 100000 == 0:
            print("SUMMARIES", j + 1, flush=True)
    ft = pd.DataFrame(result, columns=["node"] + COLS)
    assert (
        ft.node.is_unique
        and len(ft) == len(nodes)
        and np.isfinite(ft[COLS].to_numpy()).all()
    )
    ft.to_parquet(O / "GARG_FULL_FEATURES.parquet", index=False)
    evalnodes = split.account_id
    missing = split.loc[~evalnodes.isin(set(nodes)), ["account_id", "label", "fold"]]
    missing.to_csv(O / "MISSING_GRAPH_ACCOUNTS.csv", index=False)
    save(
        O / "FEATURE_VALIDATION.json",
        {
            "graph_nodes": len(nodes),
            "graph_edges_before_louvain": before,
            "graph_edges_after_louvain": reduced.number_of_edges(),
            "measures_rows": rows,
            "missing_evaluation_nodes": len(missing),
            "missing_policy": "official combine_patterns_GARGAML uses -2 for all 10 columns for a missing node",
            "neighbour_summary_exact_verified_against_official_nodes": min(
                500, len(nodes)
            ),
            "official_per_node_measures": True,
            "same_account_mapping_within_evaluation": True,
            "labels_in_features": False,
            "feature_sha256": sha(O / "GARG_FULL_FEATURES.parquet"),
            "elapsed_seconds": round(time.monotonic() - t, 2),
        },
    )
    print("FEATURES_DONE", flush=True)


def fit_one(arg):
    f, X, y, fold = arg
    idx = fold != f
    test = ~idx
    assert set(y[idx]) == {0, 1} and set(y[test]) == {0, 1}
    clf = GradientBoostingClassifier(min_samples_leaf=10, random_state=1997)
    t = time.monotonic()
    clf.fit(X[idx], y[idx])
    p = model_scores(clf, X[test])
    assert np.isfinite(p).all()
    model = O / f"GARG_BOOST_FOLD{f}.pkl"
    pred = O / f"GARG_PRED_FOLD{f}.npy"
    assert not model.exists() and not pred.exists()
    with model.open("xb") as fp:
        pickle.dump(clf, fp, protocol=5)
    np.save(pred, p, allow_pickle=False)
    return {
        "fold": f,
        "train": int(idx.sum()),
        "validation": int(test.sum()),
        "positives_train": int(y[idx].sum()),
        "positives_validation": int(y[test].sum()),
        "seconds": round(time.monotonic() - t, 2),
        "model_sha256": sha(model),
        "pred_sha256": sha(pred),
        "params": clf.get_params(),
    }


def fit():
    frozen()
    s = verify()
    v = json.loads((O / "FEATURE_VALIDATION.json").read_text())
    p = O / "GARG_FULL_FEATURES.parquet"
    assert sha(p) == v["feature_sha256"]
    d = pd.read_parquet(p).set_index("node")
    keys = s.account_id
    X = d.reindex(keys)[COLS].fillna(-2).to_numpy(np.float64)
    y = s.label.to_numpy(int)
    fold = s.fold.to_numpy(int)
    assert np.isfinite(X).all()
    missing = ~keys.isin(d.index)
    assert int(missing.sum()) == 0 == v["missing_evaluation_nodes"]
    assert np.all(X[missing] == -2)
    with get_context("fork").Pool(processes=5) as pool:
        out = pool.map(fit_one, [(f, X, y, fold) for f in range(1, 6)])
    save(O / "FIT_MANIFEST.json", out)
    print("FITS_DONE", json.dumps(out), flush=True)


def evaluate():
    frozen()
    s = verify()
    manifest = json.loads((O / "FIT_MANIFEST.json").read_text())
    z = np.full(len(s), np.nan)
    for p in manifest:
        f = p["fold"]
        mp = O / f"GARG_BOOST_FOLD{f}.pkl"
        pp = O / f"GARG_PRED_FOLD{f}.npy"
        assert sha(mp) == p["model_sha256"] and sha(pp) == p["pred_sha256"]
        z[s.fold.to_numpy() == f] = np.load(pp, allow_pickle=False)
    assert np.isfinite(z).all()
    s["score_GARG"] = z
    order = np.lexsort((s.account_id.to_numpy(), -z))
    ranks = np.empty(len(s), int)
    ranks[order] = np.arange(1, len(s) + 1)
    s["rank_score_GARG"] = ranks
    s.to_parquet(O / "ACCOUNT_SCORES_AND_FOLDS.parquet", index=False)
    rows = []
    for k in [1000, 3033, 19810]:
        hit = int(s.label.iloc[order[:k]].sum())
        rows.append(
            dict(
                model="GARG",
                AP=average_precision_score(s.label, z),
                AUROC=roc_auc_score(s.label, z),
                K=k,
                precision=hit / k,
                recall=hit / s.label.sum(),
                positives=hit,
            )
        )
    pd.DataFrame(rows).to_csv(O / "METRICS.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    {"prepare": prepare, "features": feature_stage, "fit": fit, "evaluate": evaluate}[
        sys.argv[1]
    ]()
