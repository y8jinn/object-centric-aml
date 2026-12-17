"""Configure the shared Snap ML preprocessor and fixed XGBoost factory."""
from __future__ import annotations
import numpy as np, pandas as pd
from typing import *
GFP_WINDOW_POLICY = {
    "time_window": 24,
    "vertex_stats_tw": 24,
    "fan_tw": 24,
    "degree_tw": 24,
    "scatter-gather_tw": 6,
    "temp-cycle_tw": 24,
    "lc-cycle_tw": 24,
    "lc-cycle_len": 10,
}
def import_gfp():
    try:
        import snapml
        from snapml import GraphFeaturePreprocessor
    except Exception as exc:
        raise RuntimeError(
            "\nIBM Snap ML is required.\n"
            "Install it in the active environment, e.g.:\n"
            "    pip install -U snapml\n"
            f"Original import error: {type(exc).__name__}: {exc}"
        ) from exc
    return snapml, GraphFeaturePreprocessor
def require_param(params: Mapping[str, Any], key: str) -> None:
    if key not in params:
        raise RuntimeError(
            f"Installed Snap ML GraphFeaturePreprocessor does not expose "
            f"required parameter '{key}'. Available keys: {sorted(params)}"
        )
def configure_gfp(
    GraphFeaturePreprocessor,
    num_threads: int,
):
    """
    Explicitly configure the normalized AML adaptation.

    Input columns:
        0 edge_id
        1 source_vertex
        2 target_vertex
        3 simulation_step     <- Timestamp field for GFP
        4 amount

    Vertex statistics use columns [3,4] as in the paper's AML setup
    ("Timestamp" and "Amount"), but here Timestamp is canonical simulation_step.
    """
    gfp = GraphFeaturePreprocessor()
    before = dict(gfp.get_params())

    required = [
        "num_threads",
        "time_window",
        "vertex_stats",
        "vertex_stats_tw",
        "vertex_stats_cols",
        "fan",
        "fan_tw",
        "degree",
        "degree_tw",
        "scatter-gather",
        "scatter-gather_tw",
        "temp-cycle",
        "temp-cycle_tw",
        "lc-cycle",
        "lc-cycle_tw",
        "lc-cycle_len",
    ]
    for key in required:
        require_param(before, key)

    updates = {
        "num_threads": int(num_threads),

        # Make the dynamic graph boundary explicit.
        "time_window": int(GFP_WINDOW_POLICY["time_window"]),

        # Paper AML setup uses Timestamp + Amount for vertex statistics.
        "vertex_stats": True,
        "vertex_stats_tw": int(GFP_WINDOW_POLICY["vertex_stats_tw"]),
        "vertex_stats_cols": [3, 4],

        # All documented pattern families.
        "fan": True,
        "fan_tw": int(GFP_WINDOW_POLICY["fan_tw"]),

        "degree": True,
        "degree_tw": int(GFP_WINDOW_POLICY["degree_tw"]),

        "scatter-gather": True,
        "scatter-gather_tw": int(
            GFP_WINDOW_POLICY["scatter-gather_tw"]
        ),

        "temp-cycle": True,
        "temp-cycle_tw": int(GFP_WINDOW_POLICY["temp-cycle_tw"]),

        "lc-cycle": True,
        "lc-cycle_tw": int(GFP_WINDOW_POLICY["lc-cycle_tw"]),
        "lc-cycle_len": int(GFP_WINDOW_POLICY["lc-cycle_len"]),
    }

    # Histogram bins remain the installed library defaults.
    # We do NOT label-tune *_bins.
    gfp.set_params(updates)
    after = dict(gfp.get_params())

    return gfp, before, after
def make_gfp_booster(
    booster: str,
    seed: int,
    y_train: np.ndarray,
):
    if booster == "xgboost":
        try:
            from xgboost import XGBClassifier
        except Exception as exc:
            raise RuntimeError(
                "\nXGBoost is required for --booster xgboost.\n"
                "Install it with:\n"
                "    pip install -U xgboost\n"
                "or explicitly use --booster sklearn_hist.\n"
                f"Original error: {type(exc).__name__}: {exc}"
            ) from exc

        pos = int(np.sum(y_train == 1))
        neg = int(np.sum(y_train == 0))
        scale_pos_weight = neg / pos if pos else 1.0

        model = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.10,
            subsample=1.0,
            colsample_bytree=1.0,
            min_child_weight=1.0,
            reg_lambda=1.0,
            reg_alpha=0.0,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=8,
            random_state=seed,
            scale_pos_weight=scale_pos_weight,
        )
        return model, {
            "family": "XGBClassifier",
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.10,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "min_child_weight": 1.0,
            "reg_lambda": 1.0,
            "reg_alpha": 0.0,
            "tree_method": "hist",
            "class_balance": (
                "scale_pos_weight = negatives/positives in training fold"
            ),
            "note": (
                "Fixed adapted-baseline booster; no label-driven search "
                "performed in this script."
            ),
        }

    if booster == "sklearn_hist":
        from sklearn.ensemble import HistGradientBoostingClassifier

        model = HistGradientBoostingClassifier(
            learning_rate=0.10,
            max_iter=200,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=seed,
        )
        return model, {
            "family": "HistGradientBoostingClassifier",
            "learning_rate": 0.10,
            "max_iter": 200,
            "max_leaf_nodes": 31,
            "l2_regularization": 1.0,
        }

    raise ValueError(f"Unsupported booster: {booster}")
