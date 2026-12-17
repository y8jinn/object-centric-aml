"""Assemble model inputs from regenerated blocks. No model scores are read."""

import argparse, json, hashlib
import pandas as pd
import numpy as np
from workspace import ROOT, WORK
from small import H


def assemble(task):
    """Join regenerated blocks on unique account keys and validate nested column order."""
    spec = json.loads((ROOT / "config/columns.json").read_text())["HI-Small"]
    key = {"cycle": "CYCLE_PATTERN", "fanin": "FANIN_PATTERN", "overall": "OVERALL"}[task]
    splits = pd.read_parquet(H / "08_splits/SPLITS.parquet")
    d = (
        splits.loc[splits.task.eq(key), ["account_id", "group_id", "fold", "label"]]
        .sort_values("account_id")
        .reset_index(drop=True)
    )
    assert d.account_id.is_unique and d.groupby("group_id").fold.nunique().max() == 1
    assert not d.isna().any().any()
    sig = hashlib.sha256(d.to_csv(index=False).encode()).hexdigest()
    assert sig == json.loads((ROOT / "config/split_checks.json").read_text())[key]
    d = d.set_index("account_id")
    co = pd.read_parquet(H / "06_cohort/COHORT_LABEL_FREE.parquet").set_index("account_id")
    assert co.index.is_unique

    def block(file, cols, eligible=None):
        a = pd.read_parquet(H / file, columns=["account_id"] + cols).set_index("account_id")
        assert a.index.is_unique
        if eligible:
            assert set(a.index) == set(co.index[co[eligible]])
        else:
            assert d.index.isin(a.index).all()
        return a.reindex(d.index)

    parts = [d, block("09_account_gfp/account_gfp.parquet", spec["fanin"]["G"])]
    if task == "overall":
        flags = co.loc[d.index, ["fanin", "cycle3"]].astype(np.float32)
        flags.columns = ["fanin_module_applies", "cycle3_module_applies"]
        parts.append(flags)
    contexts = []
    process = []
    for name, flag, prefix, ctx, proc in [
        (
            "fanin",
            "fanin",
            "fi__",
            "10_fanin_context/fanin_context.parquet",
            "14_fanin_process/PROCESS_FEATURES.parquet",
        ),
        (
            "cycle",
            "cycle3",
            "cy__",
            "11_cycle_context/CONTEXT.parquet",
            "12_cycle_process12/PROCESS_FEATURES.parquet",
        ),
    ]:
        if task not in [name, "overall"]:
            continue
        arm = spec[name]
        for group, file, cols in [
            (contexts, ctx, arm["G_A"][860:]),
            (process, proc, arm["G_A_P"][len(arm["G_A"]) :]),
        ]:
            b = block(file, cols, flag)
            if task == "overall":
                b = b.add_prefix(prefix)
            group.append(b)
    z = pd.concat(parts + contexts + process, axis=1).reset_index()
    assert z.columns.is_unique
    for cols in spec[task].values():
        assert list(z.columns[4 : 4 + len(cols)]) == cols
    dest = WORK / (task + ".parquet")
    tmp = dest.with_suffix(".partial")
    assert not tmp.exists()
    z.to_parquet(tmp, index=False)
    if dest.exists():
        if not pd.read_parquet(dest).equals(z):
            raise ValueError("Existing matrix differs")
        tmp.unlink()
    else:
        tmp.rename(dest)
    print(task, len(z), z.label.sum(), z.shape[1] - 4, sig, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["cycle", "fanin", "overall"])
    assemble(parser.parse_args().task)
