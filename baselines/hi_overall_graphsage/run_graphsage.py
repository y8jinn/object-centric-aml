#!/usr/bin/env python3
"""Adapt official GraphSAGE to the frozen account split; never overwrite inputs."""
import argparse, hashlib, json, os, resource, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
OFFICIAL = ROOT / "outputs/amlworld_hi_overall_gargaml_comparison_v1/official_gargaml"
sys.path.insert(0, str(OFFICIAL))
from src.methods import graphsage as gs

SOURCE = ROOT / "data/amlworld/HI-Small_Trans.csv"
SPLIT = ROOT / "outputs/external_inputs/FROZEN_SPLITS.parquet"
TX = OUT / "GRAPH_LABEL_FREE.csv"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def save(name, obj):
    p = OUT / name
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n")
    os.replace(t, p)


def frozen():
    d = pd.read_parquet(SPLIT).sort_values("account_id").reset_index(drop=True)
    assert len(d) == 396218 and d.account_id.is_unique and d.label.sum() == 5943
    assert d.groupby("overall_group").fold.nunique().max() == 1
    return d


def prepare():
    started = time.monotonic()
    d = frozen()
    meta = json.loads((OUT.parent / "external_inputs/INPUTS.json").read_text())
    n = meta["rows"]
    assert n == 5078345 and sha(TX) == meta["sha256"][str(TX.relative_to(ROOT))]
    assert not list(OUT.glob("*.pt"))
    assert "Is Laundering" not in pd.read_csv(TX, nrows=0).columns
    gs.trans_path = lambda dataset: str(TX)
    data, nodes, seconds = gs.build_graph_data(
        "HI-Small", "attributes", results_dir=str(OUT), cache=True
    )
    assert data.num_node_features == 14 and torch.isfinite(data.x).all()
    qualified = d.account_id
    assert qualified.is_unique
    ix = pd.Index(nodes).get_indexer(qualified)
    assert (ix >= 0).all() and len(set(ix)) == len(d)
    mapping = d[["account_id", "overall_group", "fold"]].copy()
    mapping["node_index"] = ix
    mapping.to_parquet(OUT / "ACCOUNT_NODE_MAPPING.parquet", index=False)
    assert len(nodes) == 515088
    ixmap = {v: i for i, v in enumerate(nodes)}
    edges = data.edge_index.cpu().numpy()
    for a, b in meta["true_edges"] + meta["false_edges"]:
        for h, j in [(a, b), (b, a)]:
            assert bool(((edges[0] == ixmap[h]) & (edges[1] == ixmap[j])).any()) == (
                [a, b] in meta["true_edges"]
            )
    # Freeze group-preserving inner splits before training. No external-fold label participates.
    masks = []
    audit = []
    for fold in range(1, 6):
        tr = d.fold.ne(fold).to_numpy()
        idx = np.flatnonzero(tr)
        cv = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=1997)
        fit, val = next(
            cv.split(
                np.zeros(len(idx)),
                d.label.to_numpy()[idx],
                d.overall_group.to_numpy()[idx],
            )
        )
        a, b = idx[fit], idx[val]
        assert set(d.overall_group.iloc[a]).isdisjoint(set(d.overall_group.iloc[b]))
        assert set(d.label.iloc[a]) == {0, 1} and set(d.label.iloc[b]) == {0, 1}
        masks.append(
            pd.DataFrame(
                {
                    "account_id": d.account_id.iloc[idx].to_numpy(),
                    "outer_fold": fold,
                    "partition": np.where(np.isin(idx, b), "validation", "fit"),
                }
            )
        )
        audit.append(
            dict(
                fold=fold,
                fit_n=len(a),
                fit_positive=int(d.label.iloc[a].sum()),
                validation_n=len(b),
                validation_positive=int(d.label.iloc[b].sum()),
                test_n=int((~tr).sum()),
                group_overlap=0,
            )
        )
    pd.concat(masks, ignore_index=True).to_parquet(
        OUT / "INNER_SPLITS.parquet", index=False
    )
    generated = pd.read_parquet(OUT / "INNER_SPLITS.parquet")
    signature = hashlib.sha256(
        generated.to_csv(index=False, lineterminator="\n").encode()
    ).hexdigest()
    assert (
        signature == "015e541f616fedc58b143026d0b926b43a9ada3b9a72a627d9e66ab8df18ac84"
    ), "Inner account assignments differ from the study"
    contract = {
        "official_commit": "efbcb017f02cf6c9b31020294af314048bb2246a",
        "account_population": len(d),
        "positive": int(d.label.sum()),
        "source_rows": n,
        "graph_nodes": len(nodes),
        "directed_edges": int(data.edge_index.shape[1]),
        "feature_names": gs.FEATURE_CONFIGS["attributes"],
        "graph": "undirected, no Louvain, source self loops dropped, parallel edges deduplicated",
        "node_mapping": "Bank:Account both ends",
        "window": "[2022-09-01 00:00,2022-09-18 16:19); labels start 2022-09-02",
        "feature_standardization": "official global unsupervised feature standardisation; transductive, no labels",
        "outer_folds": "existing 5-fold",
        "inner_folds": "first split of stratified-group 10-fold on outer training only, seed 1997; approximate 10%",
        "settings": {
            "hidden_channels": 64,
            "dropout": 0.2,
            "learning_rate": 0.001,
            "batch_size": 1024,
            "num_neighbors": [25, 10],
            "epochs": 50,
            "patience": 5,
            "seed": 1997,
            "optimizer": "Adam",
            "loss": "BCEWithLogitsLoss weighted by fit fold",
        },
        "input_sha256": {str(p.relative_to(ROOT)): sha(p) for p in [SOURCE, SPLIT, TX]},
        "inner_split_sha256": sha(OUT / "INNER_SPLITS.parquet"),
        "mapping_sha256": sha(OUT / "ACCOUNT_NODE_MAPPING.parquet"),
        "label_free_tx_sha256": sha(TX),
        "official_files_sha256": {
            str(p.relative_to(ROOT)): sha(p)
            for p in [
                OFFICIAL / "src/methods/graphsage.py",
                OFFICIAL / "scripts/graphsage_baseline.py",
            ]
        },
        "preprocess_seconds": seconds,
        "elapsed_seconds": time.monotonic() - started,
        "inner_audit": audit,
    }
    contract["graph_sha256"] = {
        p.name: sha(p) for p in OUT.glob("HI-Small_graphsage_*.pt")
    }
    assert len(contract["graph_sha256"]) == 2
    save("CONTRACT.json", contract)
    print(json.dumps(contract, indent=2), flush=True)


def graph():
    c = json.loads((OUT / "CONTRACT.json").read_text())
    for key in ("input_sha256", "official_files_sha256"):
        for p, h in c[key].items():
            assert sha(ROOT / p) == h
    for p, h in c["graph_sha256"].items():
        assert sha(OUT / p) == h
    assert (
        sha(OUT / "ACCOUNT_NODE_MAPPING.parquet") == c["mapping_sha256"]
        and sha(OUT / "INNER_SPLITS.parquet") == c["inner_split_sha256"]
    )
    data, nodes, _ = gs.build_graph_data(
        "HI-Small", "attributes", results_dir=str(OUT), cache=True
    )
    d = frozen()
    m = pd.read_parquet(OUT / "ACCOUNT_NODE_MAPPING.parquet")
    assert d.account_id.equals(m.account_id)
    return c, data, d, m


def train(fold, device):
    c, data, d, m = graph()
    start = time.monotonic()
    ix = m.node_index.to_numpy()
    outer = d.fold.ne(fold).to_numpy()
    inn = pd.read_parquet(OUT / "INNER_SPLITS.parquet")
    inn = inn[inn.outer_fold.eq(fold)].set_index("account_id").reindex(d.account_id)
    fit = outer & inn.partition.eq("fit").to_numpy()
    val = outer & inn.partition.eq("validation").to_numpy()
    assert np.array_equal(fit | val, outer) and not np.any(fit & val)
    trainmask = np.zeros(data.num_nodes, dtype=bool)
    trainmask[ix[outer]] = True
    fitmask = np.zeros_like(trainmask)
    fitmask[ix[fit]] = True
    valmask = np.zeros_like(trainmask)
    valmask[ix[val]] = True
    # Do not pass held-out labels to the learner, including its checkpoint signature.
    y = np.zeros(data.num_nodes, dtype=np.float32)
    y[ix[outer]] = d.label.to_numpy()[outer]

    def frozen_val(y_arg, train_arg, val_fraction=0.1, seed=1997):
        assert np.array_equal(train_arg, trainmask)
        return fitmask, valmask

    gs.validation_split = frozen_val
    torch.set_num_threads(4)
    if device.type == "cuda":
        # Share the device with the running server; cap this process at 8%.
        torch.cuda.set_per_process_memory_fraction(0.08, 0)
    gs.reset_peak_gpu_memory(device)
    model, info = gs.train_fold(
        data,
        trainmask,
        y,
        device,
        checkpoint_path=str(OUT / f"CHECKPOINT_FOLD{fold}.pt"),
    )
    all_scores, infer = gs.timed_score_all(model, data, device)
    pred = all_scores[ix[~outer]]
    assert np.isfinite(pred).all() and len(pred) == int((~outer).sum())
    np.save(OUT / f"PRED_FOLD{fold}.npy", pred)
    torch.save(model.state_dict(), OUT / f"MODEL_FOLD{fold}.pt")
    save(
        f"RUN_FOLD{fold}.json",
        {
            "fold": fold,
            "device": str(device),
            "info": info,
            "inference_seconds": infer,
            "elapsed_seconds": time.monotonic() - start,
            "peak_host_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "peak_gpu_mib": gs.peak_gpu_memory_mb(device),
            "pred_sha256": sha(OUT / f"PRED_FOLD{fold}.npy"),
            "model_sha256": sha(OUT / f"MODEL_FOLD{fold}.pt"),
        },
    )
    print("COMPLETE FOLD", fold, flush=True)


def evaluate():
    c, data, d, m = graph()
    old = d.copy()
    score = np.full(len(d), np.nan)
    for f in range(1, 6):
        p = OUT / f"PRED_FOLD{f}.npy"
        run = json.loads((OUT / f"RUN_FOLD{f}.json").read_text())
        assert sha(p) == run["pred_sha256"]
        score[d.fold.eq(f)] = np.load(p)
    assert np.isfinite(score).all()
    old["score_GraphSAGE"] = score
    old.to_parquet(OUT / "OOF_SCORES.parquet", index=False)
    rows = []
    folds = []
    for name, col in [("GraphSAGE + Attributes", "score_GraphSAGE")]:
        y = d.label.to_numpy()
        s = old[col].to_numpy()
        assert np.isfinite(s).all()
        base = {
            "model": name,
            "AP": average_precision_score(y, s),
            "AUROC": roc_auc_score(y, s),
            "F1_at_0.5": f1_score(y, s > 0.5),
        }
        rank = np.lexsort((d.account_id.to_numpy(), -s))
        for k in [1000, 3033, 19810]:
            pos = int(y[rank[:k]].sum())
            rows.append(
                {
                    **base,
                    "K": k,
                    "P@K": pos / k,
                    "R@K": pos / y.sum(),
                    "positives@K": pos,
                }
            )
        for f in range(1, 6):
            q = d.fold.eq(f).to_numpy()
            folds.append(
                {
                    "model": name,
                    "fold": f,
                    "n": int(q.sum()),
                    "positive": int(y[q].sum()),
                    "AP": average_precision_score(y[q], s[q]),
                    "AUROC": roc_auc_score(y[q], s[q]),
                    "F1_at_0.5": f1_score(y[q], s[q] > 0.5),
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "METRICS.csv", index=False)
    pd.DataFrame(folds).to_csv(OUT / "FOLD_METRICS.csv", index=False)
    save(
        "VALIDATION.json",
        {
            "n": len(d),
            "positive": int(d.label.sum()),
            "complete_oof": True,
            "same_accounts_labels_folds_as_existing": True,
            "contract_sha256": sha(OUT / "CONTRACT.json"),
            "oof_sha256": sha(OUT / "OOF_SCORES.parquet"),
        },
    )
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "train", "train-all", "evaluate"])
    p.add_argument("--fold", type=int, choices=range(1, 6))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    a = p.parse_args()
    if a.action == "prepare":
        prepare()
    elif a.action in ("train", "train-all"):
        assert a.action == "train-all" or a.fold is not None
        if a.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("GPU CUDA unavailable; refusing silent CPU fallback")
        for fold in range(1, 6) if a.action == "train-all" else [a.fold]:
            if (OUT / f"RUN_FOLD{fold}.json").exists():
                run = json.loads((OUT / f"RUN_FOLD{fold}.json").read_text())
                assert sha(OUT / f"PRED_FOLD{fold}.npy") == run["pred_sha256"]
                assert sha(OUT / f"MODEL_FOLD{fold}.pt") == run["model_sha256"]
                print("Reusing verified complete fold", fold, flush=True)
                continue
            train(fold, torch.device(a.device))
    else:
        evaluate()
