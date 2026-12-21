"""Build fresh, label-free graph inputs for the three HI-Small comparators."""

from pathlib import Path
import hashlib, json
import pandas as pd

R = Path(__file__).resolve().parents[1]
O = R / "outputs"
G = O / "amlworld_hi_overall_graphsage_v1"
A = O / "amlworld_hi_overall_gargaml_comparison_v1"
T = O / "amlworld_hi_overall_sagad_v1"
B = O / "external_inputs"
for folder in (G, A, T):
    if any(
        f.suffix in {".pt", ".pkl", ".parquet", ".npy", ".npz", ".csv", ".json"}
        for f in folder.iterdir()
    ):
        raise FileExistsError(f"Use a fresh workspace for {folder.name}")
B.mkdir()


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for v in iter(lambda: f.read(8388608), b""):
            h.update(v)
    return h.hexdigest()


raw = R / "data/amlworld/HI-Small_Trans.csv"


def digest(frame):
    return hashlib.sha256(
        frame.to_csv(index=False, lineterminator="\n").encode()
    ).hexdigest()


assert sha(raw) == "b19d39f515523373f991b689c07e11e7b0b95c17a2c27a87d91584ae16c5b040"
e = pd.read_parquet(O / "amlworld_hi_small_validation_v1/08_splits/SPLITS.parquet")
e = (
    e.loc[e.task == "OVERALL", ["account_id", "group_id", "label", "fold"]]
    .rename(columns={"group_id": "overall_group"})
    .sort_values("account_id")
    .reset_index(drop=True)
)
e["overall_group"] = e.overall_group.astype("int64")
assert e.account_id.is_unique and len(e) == 396218 and e.label.sum() == 5943
assert (
    digest(e) == "7d6df52ae608096412469850c35973912dae9651ad067015d172a5e31fe1e976"
), "Unexpected accounts, groups, labels or outer folds"
e.to_parquet(B / "FROZEN_SPLITS.parquet", index=False)
norm = lambda x: x.lstrip("0") or "0"
m = pd.read_csv(R / "data/amlworld/HI-Small_accounts.csv", dtype=str)
master = set(m["Bank ID"].map(norm) + ":" + m["Account Number"])
nums = set(m.loc[m["Account Number"].duplicated(False), "Account Number"])
assert len(master) == 518581 and len(nums) == 8
dup = {a for a in master if a.split(":")[1] in nums}
ev = set(e.account_id)
assert len(dup & ev) == 8
cols = [
    "Timestamp",
    "From Bank",
    "Account",
    "To Bank",
    "Account.1",
    "Amount Received",
    "Receiving Currency",
    "Amount Paid",
    "Payment Currency",
]
nodes = set()
act = set()
links = []
n = 0
with open(G / "GRAPH_LABEL_FREE.csv", "x") as g, open(
    A / "GRAPH_INPUT_LABEL_FREE.csv", "x"
) as a:
    for ch in pd.read_csv(
        raw, usecols=cols, dtype={k: str for k in cols[:5]}, chunksize=500000
    ):
        ch = ch.loc[
            (ch.Timestamp >= "2022/09/01 00:00") & (ch.Timestamp < "2022/09/18 16:19"),
            cols,
        ].copy()
        for bank, key in [("From Bank", "Account"), ("To Bank", "Account.1")]:
            ch[key] = ch[bank].map(norm) + ":" + ch[key]
            nodes.update(ch[key])
            act.update(ch.loc[ch.Timestamp >= "2022/09/02 00:00", key])
        links += ch.loc[
            ch.Account.isin(dup)
            & ch["Account.1"].isin(dup)
            & (ch.Account != ch["Account.1"]),
            ["Account", "Account.1"],
        ].values.tolist()
        ch.to_csv(g, index=False, header=n == 0)
        ch[["Account", "Account.1"]].to_csv(a, index=False, header=n == 0)
        n += len(ch)
        print(n, flush=True)
assert (
    n == 5078345
    and len(nodes) == 515088
    and nodes <= master
    and dup <= nodes
    and act == ev
)
assert len(links) == 4 and set(sum(links, [])) == dup - ev
mp = {s.split(":")[1]: s for s in ev & dup}
false = [[mp[i.split(":")[1]], mp[j.split(":")[1]]] for i, j in links]

files = [raw, B / "FROZEN_SPLITS.parquet", Path(g.name), Path(a.name)]
meta = dict(
    nodes=len(nodes),
    rows=n,
    true_edges=links,
    false_edges=false,
    duplicates=sorted(dup),
    sha256={str(p.relative_to(R)): sha(p) for p in files},
)
(B / "INPUTS.json").write_text(json.dumps(meta, indent=2))
print("External inputs verified.")
