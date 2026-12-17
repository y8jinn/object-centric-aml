"""Check the release layout without reading a ledger or fitting a model."""

from pathlib import Path
import sys, json, subprocess, ast

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts"))
from workspace import WORK

for src, dst in json.loads((root / "config/stages.json").read_text()).items():
    assert (WORK / dst).read_bytes() == (root / src).read_bytes(), dst
for file, key in [
    ("outputs/amlworld_hi_medium_validation_v1/prepare_medium.py", "SOURCES"),
    ("src/li_small_adapter.py", "SCRIPTS"),
]:
    node = next(
        n
        for n in ast.parse((WORK / file).read_text()).body
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == key
    )
    for name in ast.literal_eval(node.value):
        assert (WORK / name).is_file(), name
for dataset in ["HI-Small", "HI-Medium", "LI-Small"]:
    for stage in ["inputs", "executions", "fit"]:
        cmd = [sys.executable, "-B", str(root / "scripts/stages.py"), dataset, stage]
        output = subprocess.check_output(cmd, text=True)
        if stage == "executions":
            assert output.index("rich") < output.index("ledger_check") < output.index("assemble")
        if stage == "fit" and dataset == "HI-Small":
            assert output.count("/rank.py") == 10
print("Workspace, declared dependencies, and nine command previews passed.")

# Ordered blocks are shared across candidate and overall populations.
spec = json.loads((root / "config/columns.json").read_text())
for dataset, tasks in spec.items():
    overall = tasks["overall"]
    full = overall["M3"]
    assert len(set(full)) == len(full) == 995
    for arm, width in zip(("M0", "M1", "M2", "M3"), (860, 862, 883, 995)):
        assert overall[arm] == full[:width]
    assert full[860:862] == ["fanin_module_applies", "cycle3_module_applies"]
    for typ, prefix, start, stop, left, right in (
        ("fanin", "fi__", 862, 872, 883, 983),
        ("cycle", "cy__", 872, 883, 983, 995),
    ):
        candidate = tasks.get(typ, spec["HI-Small"][typ])
        assert candidate["G"] == full[:860]
        assert candidate["G_A"][:860] == candidate["G"]
        assert candidate["G_A_P"][:len(candidate["G_A"])] == candidate["G_A"]
        assert full[start:stop] == [prefix + c for c in candidate["G_A"][860:]]
        assert full[left:right] == [prefix + c for c in candidate["G_A_P"][len(candidate["G_A"]):]]
print("All ordered input blocks verified, including 100 + 12 process columns.")
