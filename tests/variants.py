"""Run the two staged fan-in workers on an isolated synthetic ledger."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from workspace import WORK


def check(worker):
    """Check independent class names, repeats, distinct structures and the event cap."""
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        src = tmp / "src"
        src.mkdir()
        adapter = "li_fanin_execution_batch.py"
        for name in [adapter, "exact_ocpm_structure.py", "e1_e3.py"]:
            shutil.copyfile(WORK / "src" / name, src / name)
        shutil.copyfile(WORK / "src" / worker, src / "ocpm_boundary_feasibility.py")
        (tmp / "scratch").mkdir()
        data = tmp / "data" / "amlworld"
        data.mkdir(parents=True)
        # Preserve the unmodified adapter's account-master size assertion.
        with (data / "LI-Small_accounts.csv").open("w") as stream:
            stream.write("Bank ID,Account Number,Entity ID\n")
            stream.writelines(f"1,a{i},owner{i}\n" for i in range(712688))
        base = tmp / "outputs" / "amlworld_li_small_validation_v1"
        graph = base / "02_ocel_graph"
        graph.mkdir(parents=True)
        rows = [(4, 3, 0), (8, 4, 0), (4, 5, 1), (4, 6, 1), (8, 7, 1),
                (5, 8, 2)] + [(5, 9, 8)] * 350
        frame = pd.DataFrame(
            [(i, f"1:a{s}", f"1:a{d}", pd.Timestamp(2022, 9, day))
             for i, (day, s, d) in enumerate(rows, 2)],
            columns=["txid", "source", "target", "minute"],
        )
        frame.to_parquet(graph / "transaction_edges.parquet", index=False)
        exe = base / "15_fanin_executions"
        roster = exe / "roster" / "fan_in_first_compare_v1"
        roster.mkdir(parents=True)
        (exe / "batches").mkdir()
        pd.DataFrame(dict(account_id=["1:a0", "1:a1", "1:a2"], candidate_id=[1,2,3],
                          validation_fold=1, proposed_score=[0,-1,-2])).to_parquet(
                              roster / "oof_predictions.parquet", index=False)
        import hashlib
        def digest(name):
            return hashlib.sha256((src / name).read_bytes()).hexdigest()
        (exe / "PLAN.json").write_text(json.dumps(dict(
            count=3, source_sha256=digest("ocpm_boundary_feasibility.py"),
            adapter_sha256=digest(adapter))))
        subprocess.run([sys.executable, "-B", str(src / adapter), "batch", "--start", "1",
                        "--end", "3"], check=True, cwd=tmp, stdout=subprocess.DEVNULL)
        dest = exe / "batches" / "00001_00003"
        anchors = pd.read_parquet(dest / "ANCHOR_EXECUTION_WITNESSES.parquet")
        labels = anchors.set_index("anchor_txid").variant_class
        assert labels.loc[[2,3,4,5,6]].tolist() == ["LOCAL_1"] * 4 + ["LOCAL_2"]
        assert pd.isna(labels.loc[7])
        status = pd.read_parquet(dest / "ANCHOR_STATUS.parquet").set_index("anchor_txid")
        assert status.at[7, "computation_limit_reason"] == "GRAPH_EVENT_LIMIT"
        features = pd.read_parquet(dest / "FEATURES.parquet").set_index("account_id")
        assert features.loc[["1:a0", "1:a1"], "p2_repeat_group_pairs"].tolist() == [1, 0]
        assert pd.isna(features.at["1:a2", "p2_repeat_group_pairs"])


if __name__ == "__main__":
    for worker in ("ocpm_boundary_feasibility.py", "hi_medium_exact_recurrence_recovery.py"):
        check(worker)
        print(worker, "passed")
