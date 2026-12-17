#!/usr/bin/env python3
"""Build label-free AMLworld account/event OCEL and transaction-preserving graph.

The source has no native transaction ID. ``txid`` is its physical CSV line
number (header is line 1), used for identity and audit only. Equal timestamps
do not acquire a transaction order from that line number.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import orjson
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/amlworld_feasibility_poc/transactions_projected.parquet"
ACCOUNTS = ROOT / "data/amlworld/HI-Small_accounts.csv"
POLICY = ROOT / "config/amlworld_phase3_currency_policy_v1.json"
OBS_START = "2022-09-01 00:00"
OBS_END = "2022-09-18 16:19"  # exclusive; same scope as frozen GFP input


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def norm_bank(value: str) -> str:
    return value.lstrip("0") or "0"


def attribute(name: str, value) -> dict:
    return {"name": name, "value": str(value)}


def static_attribute(name: str, value) -> dict:
    return {"name": name, "time": "1970-01-01T00:00:00Z", "value": str(value)}


def relationship(object_id: str, qualifier: str) -> dict:
    return {"objectId": object_id, "qualifier": qualifier}


def load_accounts() -> tuple[pd.DataFrame, dict[str, str]]:
    frame = pd.read_csv(ACCOUNTS, dtype=str)
    expected = {"Bank Name", "Bank ID", "Account Number", "Entity ID", "Entity Name"}
    if set(frame) != expected or frame.isna().any().any():
        raise ValueError("Account master schema or values are incomplete")
    frame["account_id"] = frame["Bank ID"].map(norm_bank) + ":" + frame["Account Number"]
    if frame.account_id.duplicated().any():
        raise ValueError("Qualified account ID is not unique")
    if (frame.groupby("Entity ID")["Entity Name"].nunique() != 1).any():
        raise ValueError("Entity ID has conflicting names")
    return frame, set(frame.account_id)


def event_from_record(row: dict, account_ids: set[str]) -> dict:
    txid = int(row["txid"])
    source, target = str(row["source"]), str(row["target"])
    if txid < 2 or source not in account_ids or target not in account_ids:
        raise ValueError(f"Invalid transaction identity/account for txid={txid}")
    timestamp = str(row["time"])
    minute = pd.Timestamp(row["minute"])
    if minute != datetime.strptime(timestamp, "%Y/%m/%d %H:%M"):
        raise ValueError(f"Raw and parsed timestamp differ at txid={txid}")
    received, paid = float(row["received"]), float(row["paid"])
    if not np.isfinite([received, paid]).all() or min(received, paid) < 0:
        raise ValueError(f"Invalid amount at txid={txid}")
    # The raw dataset has no timezone. Z is an OCEL serialization convention;
    # source_timestamp and timezone_status retain the actual source semantics.
    return {
        "id": f"AW_EVT_{txid}", "type": "TransferEvent",
        "time": minute.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "attributes": [
            attribute("transaction_id", txid),
            attribute("source_csv_line", txid),
            attribute("source_timestamp", timestamp),
            attribute("source_timezone_status", "unspecified; Z is serialization only"),
            attribute("amount_paid", paid),
            attribute("payment_currency", str(row["pcurrency"])),
            attribute("amount_received", received),
            attribute("receiving_currency", str(row["rcurrency"])),
            attribute("payment_format", str(row["format"])),
            attribute("source_file", "HI-Small_Trans.csv"),
        ],
        # A self-transfer deliberately has two relations to the same object.
        "relationships": [relationship(source, "sender"), relationship(target, "receiver")],
    }


def edge_from_event(event: dict, normalized_amount: float) -> dict:
    roles = {(r["objectId"], r["qualifier"]) for r in event["relationships"]}
    if len(roles) != 2 or {q for _, q in roles} != {"sender", "receiver"}:
        raise ValueError(f"Event roles are incomplete: {event['id']}")
    by_role = {q: obj for obj, q in roles}
    attrs = {a["name"]: a["value"] for a in event["attributes"]}
    return {
        "event_id": event["id"], "txid": int(attrs["transaction_id"]),
        "minute": pd.Timestamp(event["time"].removesuffix("Z")),
        "source": by_role["sender"], "target": by_role["receiver"],
        "amount_relative_log1p": normalized_amount,
        "received": float(attrs["amount_received"]), "rcurrency": attrs["receiving_currency"],
        "paid": float(attrs["amount_paid"]), "pcurrency": attrs["payment_currency"],
        "format": attrs["payment_format"],
    }


def write_objects(handle, accounts: pd.DataFrame, selected: set[str] | None) -> tuple[int, int]:
    if selected is not None:
        accounts = accounts.loc[accounts.account_id.isin(selected)]
    entity_names = accounts.drop_duplicates("Entity ID")[['Entity ID', 'Entity Name']]
    owned_accounts = accounts.groupby("Entity ID", sort=False)["account_id"].agg(list).to_dict()
    handle.write(b'[')
    count = 0
    for entity_id, entity_name in entity_names.itertuples(index=False, name=None):
        obj = {"id": f"ENT_{entity_id}", "type": "Entity",
               "attributes": [static_attribute("entity_name", entity_name)],
               "relationships": [relationship(x, "owns") for x in owned_accounts[entity_id]]}
        if count:
            handle.write(b',')
        handle.write(orjson.dumps(obj))
        count += 1
    for row in accounts.itertuples(index=False):
        obj = {"id": row.account_id, "type": "Account",
               "attributes": [static_attribute("bank_name", row[0]),
                              static_attribute("bank_id", row[1]),
                              static_attribute("account_number", row[2])],
               "relationships": []}
        if count:
            handle.write(b',')
        handle.write(orjson.dumps(obj))
        count += 1
    handle.write(b']')
    return len(accounts), len(entity_names)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--start", default=OBS_START)
    parser.add_argument("--end", default=OBS_END, help="Exclusive timestamp")
    parser.add_argument("--max-events", type=int, default=None,
                        help="Development smoke only; never a final analysis scope")
    parser.add_argument("--batch-size", type=int, default=10000)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.max_events is not None and args.max_events < 1):
        parser.error("batch-size and max-events must be positive")
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    if start < pd.Timestamp(OBS_START) or end > pd.Timestamp(OBS_END) or start >= end:
        parser.error("Requested interval is outside the frozen observation range")
    out = args.outdir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    accounts, account_ids = load_accounts()
    policy = json.loads(POLICY.read_text())
    medians = {k: float(v["median_received"]) for k, v in policy["medians"].items()}
    source_sql = str(SOURCE).replace("'", "''")
    query = f"""SELECT txid, time, minute, source, target, received, rcurrency,
                       paid, pcurrency, format
                FROM read_parquet('{source_sql}')
                WHERE minute >= ? AND minute < ?"""
    con = duckdb.connect()
    con.execute("SET threads = 2")
    cursor = con.execute(query, [str(start), str(end)])
    graph_writer = None
    count = 0
    touched: set[str] = set()
    seen_txids: set[int] = set()
    ocel_path = out / "account_event.jsonocel"
    graph_path = out / "transaction_edges.parquet"
    try:
        with ocel_path.open("xb") as handle:
            handle.write(b'{"objectTypes":')
            handle.write(orjson.dumps([
                {"name": "Account", "attributes": [
                    {"name": "bank_name", "type": "string"},
                    {"name": "bank_id", "type": "string"},
                    {"name": "account_number", "type": "string"}]},
                {"name": "Entity", "attributes": [{"name": "entity_name", "type": "string"}]},
            ]))
            handle.write(b',"eventTypes":')
            handle.write(orjson.dumps([{"name": "TransferEvent", "attributes": [
                {"name": name, "type": kind} for name, kind in (
                    ("transaction_id", "integer"), ("source_csv_line", "integer"),
                    ("source_timestamp", "string"), ("source_timezone_status", "string"),
                    ("amount_paid", "float"), ("payment_currency", "string"),
                    ("amount_received", "float"), ("receiving_currency", "string"),
                    ("payment_format", "string"), ("source_file", "string"))]}]))
            handle.write(b',"events":[')
            while True:
                rows = cursor.fetchmany(args.batch_size)
                if not rows or (args.max_events is not None and count >= args.max_events):
                    break
                columns = [x[0] for x in cursor.description]
                edges = []
                for values in rows:
                    if args.max_events is not None and count >= args.max_events:
                        break
                    row = dict(zip(columns, values))
                    event = event_from_record(row, account_ids)
                    txid = int(row["txid"])
                    if txid in seen_txids:
                        raise ValueError(f"Duplicate txid={txid}")
                    seen_txids.add(txid)
                    currency = str(row["rcurrency"])
                    if currency not in medians or medians[currency] <= 0:
                        raise ValueError(f"Unseen/invalid receiving currency at txid={txid}")
                    normalized = float(np.log1p(float(row["received"]) / medians[currency]))
                    edge = edge_from_event(event, normalized)
                    touched.update((edge["source"], edge["target"]))
                    if count:
                        handle.write(b',')
                    handle.write(orjson.dumps(event))
                    edges.append(edge)
                    count += 1
                if edges:
                    table = pa.Table.from_pylist(edges)
                    if graph_writer is None:
                        graph_writer = pq.ParquetWriter(graph_path, table.schema)
                    graph_writer.write_table(table)
                    print(f"events={count:,} graph_edges={count:,}", flush=True)
            handle.write(b'],"objects":')
            account_count, entity_count = write_objects(
                handle, accounts, touched if args.max_events is not None else None)
            handle.write(b'}')
    finally:
        if graph_writer is not None:
            graph_writer.close()
        con.close()
    if count == 0:
        raise ValueError("No events in requested interval")
    manifest = {
        "source": str(SOURCE), "source_sha256": digest(SOURCE),
        "account_master": str(ACCOUNTS), "account_master_sha256": digest(ACCOUNTS),
        "currency_policy": str(POLICY), "currency_policy_sha256": digest(POLICY),
        "interval": {"start_inclusive": str(start), "end_exclusive": str(end)},
        "max_events_development_only": args.max_events,
        "event_count": count, "graph_edge_count": count,
        "account_object_count": account_count, "entity_object_count": entity_count,
        "transaction_identity": "physical CSV line txid <-> AW_EVT_<txid> (one to one)",
        "same_minute_order_asserted": False,
        "event_role_qualifiers": ["sender", "receiver"],
        "object_role_qualifiers": ["owns"],
        "financial_transaction_object": False,
        "labels_or_patterns_read": False,
        "timezone": "source unspecified; Z on OCEL time is serialization convention only",
        "graph_edge_primary_key": "event_id; txid also unique",
        "gfp_join_key": "txid",
        "graph_amount": policy["shared_transaction_transform"],
        "ocel_sha256": digest(ocel_path), "graph_sha256": digest(graph_path),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"events": count, "accounts": account_count, "entities": entity_count,
                      "outdir": str(out)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
