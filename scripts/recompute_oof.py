"""Re-evaluate fresh HI-Small predictions without loading any reference results."""

import hashlib
import json
import pandas as pd
from rank import evaluate
from workspace import ROOT, WORK


def main():
    """Reject incomplete or mismatched folds before pooling the ten study arms."""
    tasks = json.loads((ROOT / "config/ranking_tasks.json").read_text())["HI-Small"]
    specs = json.loads((ROOT / "config/columns.json").read_text())["HI-Small"]
    checks = json.loads((ROOT / "config/split_checks.json").read_text())
    populations = {"overall": "OVERALL", "fanin": "FANIN_PATTERN", "cycle": "CYCLE_PATTERN"}
    keys = ["account_id", "group_id", "fold", "label"]
    results = []
    for task, arms in specs.items():
        target = tasks[task]
        for arm in arms:
            path = WORK / "ranking" / task / arm / "oof.parquet"
            z = pd.read_parquet(path, columns=keys + ["score"]).sort_values("account_id")
            signature = hashlib.sha256(z[keys].to_csv(index=False).encode()).hexdigest()
            if signature != checks[populations[task]]:
                raise ValueError(f"Account, group, fold or target mismatch in {path}")
            metrics = evaluate(z.account_id, z.label.to_numpy(), z.score.to_numpy(), target["K"])
            results.append(dict(task=task, model=arm, **target, **metrics))
    table = pd.DataFrame(results)
    dest = WORK / "ranking" / "recomputed.csv"
    table.to_csv(dest, index=False, mode="x")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
