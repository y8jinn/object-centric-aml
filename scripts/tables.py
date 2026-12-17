"""Build Tables 1–5 from pooled summaries and anonymous paired counts."""

import json
import pandas as pd
import numpy as np
from scipy.stats import binomtest
from workspace import ROOT, CONFIG


def paired(a):
    rules = {
        "materiality": {"M1", "M2"},
        "unsupported_suspicion": {"YES"},
        "unjustified_exclusion": {"YES"},
        "retention": {"RETAINED"},
        "counter_evidence": {"PASS"},
        "investigation_action": {"PASS"},
    }
    rows = []
    for (name, metric), d in a.groupby(["type", "metric"]):
        for arm in "ABC":
            status = d[arm + "_status"]
            count = d.loc[status.isin(rules[metric]), "items"].sum()
            total = d.loc[status.ne("NOT_ASSESSABLE"), "items"].sum()
            rows.append([name, metric, arm, count, total])
    fi = a.query("type=='fanin' and metric=='materiality'")
    b, c = [fi[x + "_status"].isin(rules["materiality"]) for x in "BC"]
    assert len(fi) == 48 and fi.case.is_unique
    p = binomtest(int((b & ~c).sum()), int((b != c).sum())).pvalue
    cy = a.query("type=='cycle' and metric=='retention'").copy()
    cy["gain"] = cy["items"] * (
        cy.C_status.eq("RETAINED").astype(int) - cy.B_status.eq("RETAINED").astype(int)
    )
    g = cy.groupby("case")[["items", "gain"]].sum().reindex(range(1, 29), fill_value=0)
    assert g["items"].sum() > 0
    rng = np.random.default_rng(20261205)
    rng.bit_generator.state = json.loads((ROOT / "config/retention_rng.json").read_text())
    sample = rng.integers(0, 28, (10000, 28))
    den = g["items"].to_numpy()[sample].sum(1)
    num = g.gain.to_numpy()[sample].sum(1)
    print(
        "Exact McNemar p",
        p,
        "Cycle paired percentile interval (restored RNG state)",
        np.quantile(num[den > 0] / den[den > 0], [0.025, 0.975]),
    )
    return pd.DataFrame(rows, columns=["type", "outcome", "arm", "count", "denominator"])


def main():
    out = ROOT / CONFIG["tables"]
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ROOT / "reference/ranking.csv")
    assert len(d) == 27 and not d.duplicated(["dataset", "task", "model"]).any()
    d["precision_pct"] = 100 * d.positive_at_K / d.K
    d["recall_pct"] = 100 * d.positive_at_K / d.positive
    s = d[d.dataset.eq("HI-Small")]
    tables = [
        s[["task", "n", "positive", "K"]].drop_duplicates(),
        s[s.task != "overall"],
        s[s.task == "overall"],
        d[d.dataset == "HI-Medium"],
        paired(pd.read_csv(ROOT / "reference/paired_counts.csv")),
    ]
    for i, t in enumerate(tables, 1):
        t.to_csv(out / f"table_{i}.csv", index=False)
    d[d.dataset == "LI-Small"].to_csv(out / "li_small.csv", index=False)
    cols = json.loads((ROOT / "config/columns.json").read_text())
    widths = []
    for ds, tasks in cols.items():
        for t, arms in tasks.items():
            prev = []
            for m, names in arms.items():
                assert len(names) == len(set(names)) and names[: len(prev)] == prev
                widths.append([ds, t, m, len(names)])
                prev = names
            assert len(prev) == dict(overall=995, fanin=970, cycle=883)[t]
    pd.DataFrame(widths, columns=["dataset", "task", "model", "width"]).to_csv(
        out / "table_A1.csv", index=False
    )
    print(tables[-1].to_string(index=False))


if __name__ == "__main__":
    main()
