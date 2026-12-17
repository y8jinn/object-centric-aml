"""Run one study arm on an aligned matrix with frozen group assignments."""

import argparse, json, runpy
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from workspace import ROOT, CONFIG

factory = runpy.run_path(str(ROOT / "phase3_account_prioritization/gfp_account_projection_baseline.py"))[
    "make_gfp_booster"
]
prepare_cycle = runpy.run_path(str(ROOT / "phase3_account_prioritization/evaluate_bc_detection.py"))["features"]


def evaluate(ids, y, scores, k):
    """Compute pooled ranking metrics, breaking score ties by ascending account key."""
    assert np.isfinite(scores).all() and len(set(ids)) == len(y) >= k > 0
    order = np.lexsort((np.asarray(ids, str), -scores))
    hits = int(y[order[:k]].sum())
    return dict(
        AP=average_precision_score(y, scores),
        AUROC=roc_auc_score(y, scores),
        hits=hits,
        precision=hits / k,
        recall=float(hits / y.sum()),
    )


def main():
    """Fit each fold using the fixed feature order and training-only class weight."""
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["dataset", "task", "arm", "matrix", "output"]:
        p.add_argument(key)
    a = p.parse_args()
    cols = json.loads((ROOT / "config/columns.json").read_text())[a.dataset][a.task][a.arm]
    from types import SimpleNamespace

    ref = SimpleNamespace(
        **json.loads((ROOT / "config/ranking_tasks.json").read_text())[a.dataset][a.task]
    )
    keys = ["account_id", "group_id", "fold", "label"]
    z = (
        pd.read_parquet(a.matrix, columns=keys + cols)
        .sort_values("account_id")
        .reset_index(drop=True)
    )
    assert len(z) == ref.n and z.account_id.is_unique and not z[keys].isna().any().any()
    assert z.groupby("group_id").fold.nunique().max() == 1
    assert set(z.fold) == set(range(1, 5 if a.task == "cycle" else 6))
    y = z.label.to_numpy()
    assert set(y) == {0, 1} and y.sum() == ref.positive
    out = ROOT / a.output
    out.mkdir(parents=True, exist_ok=False)
    scores = np.full(len(y), np.nan)
    if a.task != "cycle":
        x = z[cols].to_numpy(np.float32)
        assert not np.isinf(x).any()
    for f in sorted(z.fold.unique()):
        va = z.fold.eq(f).to_numpy()
        tr = ~va
        assert len(set(y[va])) == len(set(y[tr])) == 2
        if a.task == "cycle":
            train, valid = prepare_cycle(
                z.loc[tr], z.loc[va], cols[860:], cols[:860], len(cols) > 860
            )
        else:
            train, valid = x[tr], x[va]
        model, _ = factory("xgboost", CONFIG["base_seed"] + int(f), y[tr])
        model.fit(train, y[tr])
        scores[va] = model.predict_proba(valid)[:, 1]
        model.save_model(out / f"fold_{f}.json")
    metrics = evaluate(z.account_id, y, scores, int(ref.K))
    z[keys].assign(score=scores).to_parquet(out / "oof.parquet", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
