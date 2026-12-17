"""Optional, bounded HI-Small raw-to-graph test. Use a new temporary workspace."""

import os
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts"))
from workspace import CONFIG

data = (root / os.environ.get("AML_DATA", CONFIG["data"])).resolve()
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    work = tmp / "work"
    sample = tmp / "data"
    sample.mkdir()
    filename = "HI-Small_Trans.csv"
    with (data / filename).open("rb") as src, (sample / filename).open("xb") as out:
        out.write(next(src))
        count = 0
        for row in src:
            if row.startswith(b"2022/09/02"):
                out.write(row)
                count += 1
                if count == 1000:
                    break
    assert count == 1000
    accounts = "HI-Small_accounts.csv"
    (sample / accounts).symlink_to(data / accounts)
    env = dict(os.environ, AML_WORK=str(work), AML_DATA=str(sample))
    subprocess.run([sys.executable, root / "scripts/workspace.py"], env=env, check=True)
    for args in [
        ["outputs/amlworld_feasibility_poc/project_transactions.py"],
        ["src/account_event_ocel.py", "--outdir", "example", "--max-events", "1000"],
    ]:
        subprocess.run([sys.executable, *args], cwd=work, env=env, check=True)
    ledger = pd.read_parquet(
        work / "outputs/amlworld_feasibility_poc/transactions_projected.parquet"
    )
    edges = pd.read_parquet(work / "example/transaction_edges.parquet")
    assert len(edges) == count and edges.txid.is_unique and "label" not in edges
    for field in ["source", "target", "minute", "paid", "received", "rcurrency", "pcurrency"]:
        pd.testing.assert_series_equal(
            ledger.set_index("txid")[field].sort_index(),
            edges.set_index("txid")[field].sort_index(),
            check_dtype=False,
        )
    stage = runpy.run_path(str(work / "src/gfp_account_projection_baseline.py"))
    _, gfp = stage["import_gfp"]()
    stage["configure_gfp"](gfp, num_threads=12)
    print("Sample projection, 1,000 graph rows and Snap ML configuration passed.")
