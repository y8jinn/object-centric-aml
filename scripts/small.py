"""HI-Small adapters for the shared computation kernels."""

import sys
import numpy as np
import pandas as pd
from workspace import WORK

OUT = WORK / "outputs"
P = OUT / "amlworld_phase3_first_paired_v1"
H = OUT / "amlworld_hi_small_validation_v1"
SRC = WORK / "src"


def adapt():
    """Bind shared kernels to HI-Small names, dates and population guards."""
    H.mkdir()
    for name, source in {
        "01_input_v2": OUT / "amlworld_evaluation_truth_v1",
        "02_ocel_graph": OUT / "amlworld_account_event_ocel_v1/full",
        "05_shortcycles": OUT / "amlworld_shortcycles_target_candidates_v1",
        "09_account_gfp": OUT / "amlworld_gfp_account_safe_v1",
        "10_fanin_context": P / "fan_in_context_v1",
    }.items():
        if not source.is_dir():
            raise FileNotFoundError(source)
        (H / name).symlink_to(source, target_is_directory=True)
    fi = pd.read_parquet(P / "candidates.parquet").query("typology=='fan_in'")
    assert len(fi) == 60663 and fi.account_id.is_unique
    (H / "09_fanin_base").mkdir()
    fi.to_parquet(H / "09_fanin_base/candidates.parquet", index=False)
    (H / "04_fanin_candidates").mkdir()
    fi.to_parquet(H / "04_fanin_candidates/FANIN_CANDIDATES.parquet", index=False)
    for name in [
        "small_truth",
        "cycle_context",
        "cycle_process12",
        "fanin_e123",
        "fanin_execution_batch",
        "role_ledger_check",
        "aggregate_hi_process",
    ]:
        text = (SRC / f"li_{name}.py").read_text()
        for a, b in [
            ("amlworld_li_small_validation_v1", H.name),
            ("LI-Small", "HI-Small"),
            ("2022-09-17 15:29", "2022-09-18 16:19"),
            ("2022-09-17 15:28", "2022-09-18 16:18"),
            ("datetime(2022,9,17,15,29)", "datetime(2022,9,18,16,19)"),
            ("712688", "518581"),
            ("6924049", "5078345"),
            ("5399242", "3963424"),
            ("82865", "60663"),
            ("641", "565"),
            ("transaction_truth_evaluator_only.parquet", "transaction_truth.parquet"),
        ]:
            text = text.replace(a, b)
        compile(text, name, "exec")
        (SRC / f"small_{name}.py").write_text(text)


def split():
    """Keep lexicographic cycle representatives and numeric overall components."""
    from sklearn.model_selection import StratifiedGroupKFold
    import duckdb, runpy

    helpers = runpy.run_path(str(SRC / "li_group_splits.py"))
    component, edges = helpers["component"], helpers["grouping_edges"]
    data = (
        pd.read_parquet(H / "06_cohort/COHORT_LABEL_FREE.parquet")
        .sort_values("account_id")
        .reset_index(drop=True)
    )
    y = pd.read_parquet(H / "07_truth_v2/ACCOUNT_LABELS_EVALUATOR_ONLY.parquet")
    data = data.merge(y, on="account_id", validate="1:1")
    owner = pd.read_csv(WORK / "data/amlworld/HI-Small_accounts.csv", dtype=str)
    owner["account_id"] = (
        owner["Bank ID"].map(lambda s: s.lstrip("0") or "0") + ":" + owner["Account Number"]
    )
    data = data.merge(
        owner[["account_id", "Entity ID"]], how="left", on="account_id", validate="1:1"
    )
    assert len(data) == 396218 and data["Entity ID"].notna().all()
    fi = (
        pd.read_parquet(P / "split_assignment.parquet")
        .query("typology=='fan_in'")
        .set_index("account_id")
    )
    data["fi_group"] = data.account_id.map(fi.group_id)
    assert data.fi_group.notna().equals(data.fanin)
    fan = data[data.fanin & data.fanin_center.notna()].copy()
    fan["fold"] = fan.account_id.map(fi.validation_fold).astype(int)
    fan["group_id"] = fan.fi_group
    fan["label"] = fan.fanin_center.astype(int)
    fan["task"] = "FANIN_PATTERN"
    routes = pd.read_parquet(H / "05_shortcycles/ROUTES.parquet")
    members = pd.read_parquet(H / "05_shortcycles/MEMBERS.parquet")
    cy = data.loc[data.cycle3].copy().reset_index(drop=True)
    ids = pd.Index(cy.account_id)
    members = members[members.route_id.isin(routes.loc[routes.hop.eq(3), "route_id"])].copy()
    members["i"] = ids.get_indexer(members.account_id)
    assert members.i.min() >= 0
    with duckdb.connect() as db:
        db.register("nodes", cy[["account_id"]])
        tx = db.execute(
            """SELECT DISTINCT source,target FROM read_parquet(?) e JOIN nodes a ON e.source=a.account_id
          JOIN nodes b ON e.target=b.account_id WHERE minute>=TIMESTAMP '2022-09-02' AND minute<TIMESTAMP '2022-09-18 16:19'""",
            [str(H / "02_ocel_graph/transaction_edges.parquet")],
        ).df()
    g = component(
        len(cy),
        [
            edges(cy["Entity ID"], np.arange(len(cy))),
            (members.i.to_numpy(), members.groupby("route_id").i.transform("min").to_numpy()),
            (ids.get_indexer(tx.source), ids.get_indexer(tx.target)),
        ],
    )
    cy["group_id"] = cy.groupby(g).account_id.transform("min")
    data["cy_group"] = data.account_id.map(cy.set_index("account_id").group_id)
    assert cy.cycle_pattern.notna().all()
    cy["label"] = cy.cycle_pattern.astype(int)
    cy["task"] = "CYCLE_PATTERN"
    data["group_id"] = component(
        len(data),
        [edges(data[k], np.arange(len(data))) for k in ["Entity ID", "fi_group", "cy_group"]],
    )
    data["task"] = "OVERALL"
    for z, k in [(cy, 4), (data, 5)]:
        z["fold"] = 0
        for i, (_, va) in enumerate(
            StratifiedGroupKFold(k, shuffle=True, random_state=20260807).split(
                np.zeros(len(z)), z.label.to_numpy(), z.group_id.to_numpy()
            ),
            1,
        ):
            z.loc[va, "fold"] = i
    keys = ["task", "account_id", "group_id", "label", "fold"]
    result = pd.concat([z[keys] for z in [fan, cy, data]], ignore_index=True)
    result.group_id = result.group_id.astype(str)
    folder = H / "08_splits"
    folder.mkdir()
    result.to_parquet(folder / "SPLITS.parquet", index=False)
    print(result.groupby("task").label.agg(["size", "sum"]))


if __name__ == "__main__":
    {"adapt": adapt, "split": split}[sys.argv[1]]()
