"""Exercise the actual event mapping, graph projection, episode and path routines."""

from pathlib import Path
import tempfile, sys, json, runpy, subprocess
import numpy as np, pandas as pd
from jsonschema import Draft202012Validator

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts"))
from rank import evaluate, prepare_cycle
from workspace import WORK

assert __debug__


def load(name):
    return runpy.run_path(str(root / name))


event = load("phase1_data_preparation/account_event_ocel.py")
e = event["event_from_record"](
    dict(
        txid=2,
        source="1:a",
        target="2:a",
        time="2022/09/02 00:00",
        minute="2022-09-02 00:00",
        paid=100,
        received=99,
        pcurrency="Euro",
        rcurrency="Euro",
        format="Wire",
    ),
    {"1:a", "2:a"},
)
assert [r["qualifier"] for r in e["relationships"]] == ["sender", "receiver"]
assert event["edge_from_event"](e, np.log1p(1))["source"] == "1:a"
fi = load("phase3_account_prioritization/fanin_context.py")
for key in ["select_050", "select_073"]:
    result = fi[key](np.array([1, 1, 2]), np.array(["a", "b", "c"]), np.ones(3))
    assert result and len(result["senders"]) == 3
t = pd.DataFrame({"g": [np.nan, 1, 2], "c": [1.0, 3.0, np.nan]})
_, v = prepare_cycle(t[:2], t[2:], ["c"], ["g"], True)
assert v.c.iloc[0] == 2
assert evaluate(["b", "a"], np.array([0, 1]), np.array([0.5, 0.5]), 1)["hits"] == 1
for p in (root / "protocol").glob("*SCHEMA*.json"):
    d = json.loads(p.read_text())
    for s in d.values() if p.name.startswith("EXACT") else [d]:
        Draft202012Validator.check_schema(s)
with tempfile.TemporaryDirectory() as tmp:
    b = Path(tmp) / "search"
    subprocess.run(
        ["g++", "-O2", "-std=c++17", WORK / "src/multihop_temporal_cycles.cpp", "-o", b], check=True
    )
    for file, args in [
        ("test_multihop_temporal_cycles", [b]),
        ("test_cycle_execution_evidence", []),
        ("test_amlworld_cycle_generalized_context", []),
    ]:
        subprocess.run([sys.executable, "-B", WORK / f"src/{file}.py", *args], check=True)
print("Smoke checks passed.")
