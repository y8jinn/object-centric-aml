#!/usr/bin/env python3
"""AMLworld label-free calibrated GFP; load window or full run is explicit."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import platform
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/amlworld_feasibility_poc/transactions_projected.parquet"
RAW = ROOT / "data/amlworld/HI-Small_Trans.csv"
ACCOUNTS = ROOT / "data/amlworld/HI-Small_accounts.csv"
STAGE043 = ROOT / "src/gfp_account_projection_baseline.py"
DEFAULT_OUT = ROOT / "outputs/amlworld_gfp_calibrated_v1"
PILOT_START = "2022-09-12 00:00"
PILOT_END = "2022-09-12 06:00"  # exclusive
OBS_START = "2022-09-01 00:00"
OBS_END = "2022-09-18 16:19"  # exclusive; last observed minute is 16:18
CAL_START = "2022-09-01 00:00"
CAL_END = "2022-09-02 00:00"
LOAD_START = "2022-09-04 12:00"
LOAD_END = "2022-09-04 14:00"
LOG = logging.getLogger("amlworld_gfp")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def norm_bank(s):
    return s.lstrip("0") or "0"


def load_stage043():
    spec = importlib.util.spec_from_file_location("gfp_stage043_readonly", STAGE043)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope", choices=("load", "full"), default="load")
    p.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--max-wall-seconds", type=float, default=180)
    p.add_argument("--max-rss-mib", type=float, default=8192)
    args = p.parse_args()
    run_started = time.monotonic()
    if args.threads < 1 or args.batch_size < 1:
        p.error("threads and batch-size must be positive")
    out = args.outdir.resolve() / args.scope
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {out}")
    out.mkdir(parents=True, exist_ok=False)
    LOG.setLevel(logging.INFO)
    LOG.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(sys.stdout),
                    logging.FileHandler(out / "run.log", mode="x", encoding="utf-8")):
        handler.setFormatter(formatter)
        LOG.addHandler(handler)
    start = datetime.fromisoformat(CAL_END if args.scope == "full" else LOAD_START)
    end = datetime.fromisoformat(OBS_END if args.scope == "full" else LOAD_END)
    warm_start = start - timedelta(minutes=1440)
    LOG.info("START scope=%s input=%s", args.scope, SOURCE)
    LOG.info("RANGE warmup_start=%s target_start=%s end_exclusive=%s", warm_start, start, end)
    LOG.info("OUTPUT=%s threads=%d batch_size=%d limits=(%s seconds, %s MiB)",
             out, args.threads, args.batch_size, args.max_wall_seconds, args.max_rss_mib)
    LOG.info("AMOUNT_POLICY=%s", ROOT / "config/amlworld_phase3_currency_policy_v1.json")
    stage = load_stage043()
    snapml, GFP = stage.import_gfp()
    gfp, before, _ = stage.configure_gfp(GFP, num_threads=args.threads)
    # AMLSim uses simulation steps. AMLworld timestamps are observed minutes.
    # Deliberate AMLworld choice: 6h local scatter and 24h local graph,
    # subject to the scope audit; this is not an AMLSim-step conversion.
    windows = {"time_window": 1440, "vertex_stats_tw": 1440,
               "fan_tw": 1440, "degree_tw": 1440,
               "scatter-gather_tw": 360, "temp-cycle_tw": 1440,
               "lc-cycle_tw": 1440}
    gfp.set_params({**windows, "lc-cycle_len": 12,
                    "lc-cycle_bins": list(range(2, 13))})
    params = dict(gfp.get_params())
    assert all(params[k] == v for k, v in windows.items())
    LOG.info("GFP_SETTINGS windows_minutes=%s lc_cycle_len=%s lc_cycle_bins=%s",
             windows, params["lc-cycle_len"], params["lc-cycle_bins"])

    accounts = pd.read_csv(ACCOUNTS, dtype=str, usecols=["Bank ID", "Account Number"])
    account_keys = (accounts["Bank ID"].map(norm_bank) + ":" + accounts["Account Number"]).tolist()
    if len(account_keys) != len(set(account_keys)):
        raise ValueError("Non-unique qualified account keys")
    # Sorted frozen universe includes accounts with no transaction in the pilot.
    account_keys.sort()
    account_index = {key: i + 1 for i, key in enumerate(account_keys)}
    origin = datetime.fromisoformat(OBS_START)
    source_sql = str(SOURCE).replace("'", "''")
    con = duckdb.connect()
    con.execute("SET threads = 2")
    calibration = con.execute(f"SELECT rcurrency, COUNT(*) n, MEDIAN(received) median_received "
        f"FROM read_parquet('{source_sql}') WHERE minute >= ? AND minute < ? "
        f"GROUP BY rcurrency ORDER BY rcurrency", [CAL_START, CAL_END]).fetchall()
    medians = {currency: float(median) for currency, n, median in calibration}
    if len(medians) != 15 or any(n < 100 or median <= 0 for _, n, median in calibration):
        raise ValueError("Currency calibration coverage/median failed")
    LOG.info("CALIBRATION period=[%s,%s) currencies=%d rows=%d",
             CAL_START, CAL_END, len(medians), sum(row[1] for row in calibration))
    # Query only label-free columns. Source was made by project_transactions.py from
    # physical CSV lines; txid is the CSV line number, not a native source ID.
    query = f"""SELECT txid, minute, source, target, received, rcurrency,
                       paid, pcurrency, format
                FROM read_parquet('{source_sql}')
                WHERE minute >= ? AND minute < ?
                ORDER BY minute, txid"""
    frame = con.execute(query, [warm_start, end]).fetch_df()
    con.close()
    LOG.info("INPUT_LOADED rows=%d warmup_rows=%d target_rows=%d",
             len(frame), int((frame.minute < start).sum()), int((frame.minute >= start).sum()))
    if frame.empty or frame.txid.duplicated().any() or frame.minute.isna().any():
        raise ValueError("Empty/duplicate/missing timestamp input")
    if frame.received.isna().any() or (frame.received < 0).any():
        raise ValueError("Invalid received amount")
    src = frame.source.map(account_index)
    dst = frame.target.map(account_index)
    if src.isna().any() or dst.isna().any():
        raise ValueError("Transaction account absent from qualified account universe")
    frame["gfp_amount_normalized"] = np.log1p(frame.received.to_numpy(float) /
        frame.rcurrency.map(medians).to_numpy(float))
    if not np.isfinite(frame.gfp_amount_normalized).all():
        raise ValueError("Invalid normalized amount")
    frame["gfp_minute"] = ((frame.minute - origin).dt.total_seconds() / 60).astype(np.int64)
    frame["is_target"] = frame.minute >= start
    frame["gfp_source_vertex"] = src.astype(np.int64)
    frame["gfp_target_vertex"] = dst.astype(np.int64)
    # Dimensionless ratio to a fixed, earlier, label-free per-currency median.
    # This is not an FX value conversion; raw amounts stay in the sidecar.
    elapsed = 0.0
    feature_count = None
    target_count = 0
    batch_count = 0
    peak_rss_kb = 0
    step = 0
    feature_writer = None
    mapping_writer = None
    feature_columns = None
    n = len(frame)
    while step < n:
        # Batches are bounded by batch-size, but equal-minute rows stay together.
        stop = min(n, step + args.batch_size)
        while stop < n and frame.gfp_minute.iat[stop] == frame.gfp_minute.iat[stop - 1]:
            stop += 1
        batch = frame.iloc[step:stop]
        x = np.column_stack((batch.txid.to_numpy(np.float64),
                             batch.gfp_source_vertex.to_numpy(np.float64),
                             batch.gfp_target_vertex.to_numpy(np.float64),
                             batch.gfp_minute.to_numpy(np.float64),
                             batch.gfp_amount_normalized.to_numpy(np.float64)))
        t0 = time.monotonic()
        y = np.asarray(gfp.transform(x))  # same stateful GFP instance for every batch
        elapsed += time.monotonic() - t0
        if y.ndim != 2 or y.shape[0] != len(batch) or y.shape[1] <= 5:
            raise ValueError(f"Unexpected GFP shape: {y.shape}")
        if not np.array_equal(y[:, 0].astype(np.int64), batch.txid.to_numpy(np.int64)):
            raise ValueError("GFP output transaction order changed")
        width = y.shape[1] - 5
        if feature_count is None:
            feature_count = width
        elif feature_count != width:
            raise ValueError("GFP feature width changed")
        mask = batch.is_target.to_numpy(bool)
        if mask.any():
            data = {"txid": batch.txid.to_numpy(np.int64)[mask],
                    "raw_gfp_minute": y[mask, 3],
                    "amount_relative_log1p": y[mask, 4]}
            for j in range(width):
                data[f"gfp_f{j:04d}"] = y[mask, j + 5]
            feature_batch = pd.DataFrame(data)
            mapping_batch = batch.loc[batch.is_target, ["txid", "minute", "source", "target",
                "received", "rcurrency", "paid", "pcurrency", "format", "gfp_amount_normalized", "gfp_minute",
                "gfp_source_vertex", "gfp_target_vertex"]]
            ft = pa.Table.from_pandas(feature_batch, preserve_index=False)
            mt = pa.Table.from_pandas(mapping_batch, preserve_index=False)
            if feature_writer is None:
                feature_writer = pq.ParquetWriter(out / "transaction_gfp.parquet", ft.schema)
                mapping_writer = pq.ParquetWriter(out / "transaction_mapping.parquet", mt.schema)
                feature_columns = list(feature_batch.columns)
            feature_writer.write_table(ft)
            mapping_writer.write_table(mt)
            target_count += int(mask.sum())
        step = stop
        batch_count += 1
        if sys.platform.startswith("linux"):
            peak_rss_kb = max(peak_rss_kb, int(Path("/proc/self/status").read_text().split("VmHWM:")[1].split()[0]))
        if batch_count == 1 or batch_count % 25 == 0 or step == n:
            LOG.info("PROGRESS rows=%d/%d target_rows=%d batches=%d last_minute=%s rss_mib=%.1f elapsed_s=%.1f",
                     step, n, target_count, batch_count, batch.minute.iloc[-1],
                     peak_rss_kb / 1024, time.monotonic() - run_started)
        if peak_rss_kb > args.max_rss_mib * 1024 or time.monotonic() - run_started > args.max_wall_seconds:
            if feature_writer: feature_writer.close(); mapping_writer.close()
            reason = "rss_limit" if peak_rss_kb > args.max_rss_mib * 1024 else "wall_limit"
            (out / "aborted.json").write_text(json.dumps({"reason": reason, "processed_rows": step,
                "input_rows": n, "peak_rss_kb": peak_rss_kb,
                "wall_seconds": time.monotonic() - run_started, "last_minute": str(batch.minute.iloc[-1])}, indent=2) + "\n")
            LOG.error("SAFETY_STOP reason=%s processed_rows=%d/%d details=%s", reason, step, n, out / "aborted.json")
            raise RuntimeError(f"Stopped at safety limit: {reason}; see {out / 'aborted.json'}")
    if step != n:
        raise RuntimeError("Batch cursor did not cover input")
    if target_count == 0:
        raise ValueError("No target transactions")
    feature_writer.close()
    mapping_writer.close()
    # Every target row is written once in source order, using the same txid.
    if target_count != int(frame.is_target.sum()):
        raise ValueError("Feature/transaction mapping count mismatch")
    pd.DataFrame({"account_key": account_keys,
                  "gfp_vertex": np.arange(1, len(account_keys) + 1)}).to_parquet(
                      out / "account_mapping.parquet", index=False)
    identity = {"raw_csv_sha256": sha256(RAW), "projected_parquet_sha256": sha256(SOURCE),
                "accounts_sha256": sha256(ACCOUNTS), "stage043_sha256": sha256(STAGE043),
                "script_sha256": sha256(Path(__file__))}
    manifest = {"scope": args.scope, "target_start_inclusive": str(start),
                "target_end_exclusive": str(end), "warmup_start_inclusive": str(warm_start),
                "input_rows": n, "warmup_rows": int((~frame.is_target).sum()),
                "target_rows": target_count, "batches": batch_count,
                "gfp_transform_seconds": elapsed,
                "wall_seconds": time.monotonic() - run_started,
                "rows_per_wall_second": n / (time.monotonic() - run_started),
                "gfp_rows_per_transform_second": n / elapsed if elapsed else None,
                "peak_process_rss_kb": peak_rss_kb, "gfp_engineered_feature_count": feature_count,
                "feature_count": len(feature_columns) - 1,
                "feature_columns": feature_columns, "output_bytes": {
                    name: (out / name).stat().st_size for name in
                    ("transaction_gfp.parquet", "transaction_mapping.parquet", "account_mapping.parquet")},
                "input_schema": ["CSV line number", "qualified source vertex", "qualified target vertex",
                                 "elapsed real minutes from 2022-09-01 00:00", "log1p(Amount Received / 2022-09-01 currency median)"],
                "amount_policy": "Fixed label-free 2022-09-01 per-currency median; GFP amount=log1p(Amount Received/median); same transform for GFP and GFP+Context. Raw received/paid and currencies remain in sidecar. Not an FX conversion.",
                "currency_calibration": [{"currency": c, "n": int(n), "median_received": float(m)} for c,n,m in calibration],
                "currency_calibration_period": [CAL_START, CAL_END],
                "evaluation_earliest_time": CAL_END,
                "max_wall_seconds": args.max_wall_seconds, "max_rss_mib": args.max_rss_mib,
                "log_path": str(out / "run.log"),
                "time_policy": "Naive observed minute, timezone unknown; equal-minute rows never split between batches and have no known within-minute order.",
                "graph_state_policy": "One GraphFeaturePreprocessor object across every ordered batch, including warmup and target; no fit or reset at target boundary.",
                "snapml_version": __import__("importlib.metadata", fromlist=["version"]).version("snapml"),
                "python_version": platform.python_version(), "threads": args.threads,
                "batch_size": args.batch_size, "gfp_params_before": before,
                "gfp_params_after": params, "input_hashes": identity,
                "output_hashes": {name: sha256(out / name) for name in
                    ("transaction_gfp.parquet", "transaction_mapping.parquet", "account_mapping.parquet")},
                "labels_read_by_gfp": False, "full_run_autostarted": args.scope == "full"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    LOG.info("COMPLETE manifest=%s input_rows=%d target_rows=%d batches=%d feature_count=%d wall_s=%.1f peak_rss_mib=%.1f",
             out / "manifest.json", n, target_count, batch_count, manifest["feature_count"],
             manifest["wall_seconds"], peak_rss_kb / 1024)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        LOG.exception("RUN_FAILED")
        raise
