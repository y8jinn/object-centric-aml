"""Check keyed table cells against fixed targets at the paper's display precision."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / json.loads((ROOT / "config/runtime.json").read_text())["tables"]

# Rows encode dataset, task, model, n, positives, K, AP, AUROC, P@K (%), R@K (%), hits.
# M0 through M3 denote G, G+I, G+I+C and G+I+C+P in overall comparisons.
# G_A and G_A_P denote G+C and G+C+P within a structural candidate group.
RANKINGS = {
    "table_2": [
        ("HI-Small", "fanin", "G", 60659, 31, 3033, "0.3470", "0.9752", "0.92", "90.32", 28),
        ("HI-Small", "fanin", "G_A", 60659, 31, 3033, "0.4445", "0.9875", "0.92", "90.32", 28),
        ("HI-Small", "fanin", "G_A_P", 60659, 31, 3033, "0.4551", "0.9929", "0.96", "93.55", 29),
        ("HI-Small", "cycle", "G", 565, 40, 28, "0.6865", "0.9386", "75.00", "52.50", 21),
        ("HI-Small", "cycle", "G_A", 565, 40, 28, "0.8296", "0.9811", "82.14", "57.50", 23),
        ("HI-Small", "cycle", "G_A_P", 565, 40, 28, "0.8387", "0.9806", "85.71", "60.00", 24),
    ],
    "table_3": [
        ("HI-Small", "overall", "M0", 396218, 5943, 19810, "0.4073", "0.8993", "16.22", "54.06", 3213),
        ("HI-Small", "overall", "M1", 396218, 5943, 19810, "0.4099", "0.9019", "16.25", "54.18", 3220),
        ("HI-Small", "overall", "M2", 396218, 5943, 19810, "0.4109", "0.9042", "16.23", "54.11", 3216),
        ("HI-Small", "overall", "M3", 396218, 5943, 19810, "0.4218", "0.9051", "16.55", "55.17", 3279),
        ("HI-Small", "overall", "GARG", 396218, 5943, 19810, "0.0716", "0.7022", "5.95", "19.84", 1179),
        ("HI-Small", "overall", "GraphSAGE", 396218, 5943, 19810, "0.3703", "0.9031", "16.35", "54.50", 3239),
        ("HI-Small", "overall", "SAGAD", 396218, 5943, 19810, "0.3382", "0.8873", "15.32", "51.05", 3034),
    ],
    "table_4": [
        ("HI-Medium", "overall", "M0", 1671263, 40528, 83563, "0.5014", "0.9179", "26.59", "54.82", 22216),
        ("HI-Medium", "overall", "M1", 1671263, 40528, 83563, "0.5036", "0.9197", "26.70", "55.05", 22311),
        ("HI-Medium", "overall", "M2", 1671263, 40528, 83563, "0.5074", "0.9210", "26.84", "55.34", 22430),
        ("HI-Medium", "overall", "M3", 1671263, 40528, 83563, "0.5227", "0.9231", "27.29", "56.28", 22808),
        ("HI-Medium", "fanin", "G", 330652, 274, 16533, "0.4960", "0.9822", "1.54", "92.70", 254),
        ("HI-Medium", "fanin", "G_A", 330652, 274, 16533, "0.6460", "0.9921", "1.59", "95.99", 263),
        ("HI-Medium", "fanin", "G_A_P", 330652, 274, 16533, "0.6731", "0.9932", "1.60", "96.72", 265),
        ("HI-Medium", "cycle", "G", 7728, 209, 386, "0.7707", "0.9841", "49.48", "91.39", 191),
        ("HI-Medium", "cycle", "G_A", 7728, 209, 386, "0.8058", "0.9881", "49.48", "91.39", 191),
        ("HI-Medium", "cycle", "G_A_P", 7728, 209, 386, "0.8393", "0.9932", "51.04", "94.26", 197),
    ],
    "li_small": [
        ("LI-Small", "overall", "M0", 540566, 4864, 27028, "0.1275", "0.8715", "6.94", "38.55", 1875),
        ("LI-Small", "overall", "M1", 540566, 4864, 27028, "0.1316", "0.8766", "7.19", "39.93", 1942),
        ("LI-Small", "overall", "M2", 540566, 4864, 27028, "0.1272", "0.8761", "7.07", "39.27", 1910),
        ("LI-Small", "overall", "M3", 540566, 4864, 27028, "0.1308", "0.8758", "7.20", "40.03", 1947),
    ],
}

# For each outcome, the fan-in A/B/C counts precede the cycle A/B/C counts.
COUNTS = {
    "materiality": "35/48 27/48 7/48 7/28 7/28 5/27",
    "unsupported_suspicion": "23/48 12/48 4/48 0/28 0/28 0/28",
    "unjustified_exclusion": "1/48 4/48 0/48 5/28 5/28 1/28",
    "retention": "60/64 58/64 64/64 133/176 135/176 166/176",
    "counter_evidence": "19/48 25/48 42/48 19/28 21/28 22/28",
    "investigation_action": "19/48 19/48 30/48 28/28 25/28 28/28",
}
WIDTHS = {
    "overall": {"M0": 860, "M1": 862, "M2": 883, "M3": 995},
    "fanin": {"G": 860, "G_A": 870, "G_A_P": 970},
    "cycle": {"G": 860, "G_A": 871, "G_A_P": 883},
}


def compare(name, key, expected, value):
    rows = pd.read_csv(OUT / f"{name}.csv")
    actual = {}
    for row in rows.itertuples(index=False):
        identity = key(row)
        if identity in actual:
            raise AssertionError(f"{name} duplicate {identity}")
        actual[identity] = value(row)
    if actual.keys() != expected.keys():
        raise AssertionError(
            f"{name} missing {expected.keys() - actual.keys()}, unexpected {actual.keys() - expected.keys()}"
        )
    for identity, cells in expected.items():
        if actual[identity] != cells:
            raise AssertionError(f"{name} {identity} expected {cells}, got {actual[identity]}")


def model_key(row):
    return row.dataset, row.task, row.model


def ranking_values(row):
    return (
        row.n, row.positive, row.K, f"{row.AP:.4f}", f"{row.AUROC:.4f}",
        f"{row.precision_pct:.2f}", f"{row.recall_pct:.2f}", row.positive_at_K,
    )


def main():
    populations = {
        "overall": (396218, 5943, 19810),
        "fanin": (60659, 31, 3033),
        "cycle": (565, 40, 28),
    }
    compare("table_1", lambda r: r.task, populations, lambda r: (r.n, r.positive, r.K))
    for name, rows in RANKINGS.items():
        compare(name, model_key, {r[:3]: r[3:] for r in rows}, ranking_values)
    groups = [(typ, arm) for typ in ("fanin", "cycle") for arm in "ABC"]
    outcomes = {
        (typ, metric, arm): tuple(map(int, cell.split("/")))
        for metric, counts in COUNTS.items()
        for (typ, arm), cell in zip(groups, counts.split(), strict=True)
    }
    compare("table_5", lambda r: (r.type, r.outcome, r.arm), outcomes, lambda r: (r.count, r.denominator))
    widths = {
        (dataset, task, model): width
        for dataset in ("HI-Small", "HI-Medium", "LI-Small")
        for task, models in WIDTHS.items()
        if dataset != "LI-Small" or task == "overall"
        for model, width in models.items()
    }
    compare("table_A1", model_key, widths, lambda r: r.width)
    print("Passed: 3 populations, 27 ranking rows, 36 investigation cells and 24 feature counts.")


if __name__ == "__main__":
    main()
