#!/usr/bin/env python3
"""Project frozen AMLworld GFP transactions to a label-free account table.

Reuses Stage043/205's outgoing/incoming mean/max aggregation. The 24 identified
rolling-moment columns are excluded before aggregation. Absent directions remain
NULL; no transactions or accounts are silently discarded or zero-imputed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / 'outputs/amlworld_gfp_calibrated_v1/full'
DEFAULT_OUT = ROOT / 'outputs/amlworld_gfp_account_safe_v1'
PREFIXES = ('out_mean__', 'out_max__', 'in_mean__', 'in_max__')
EXCLUDED_INDICES = tuple(b + j for b in (185, 198, 211, 224) for j in (5, 6, 7, 10, 11, 12))
EXCLUDED = tuple(f'gfp_f{i:04d}' for i in EXCLUDED_INDICES)


def sql_path(path: Path) -> str:
    return "'" + str(path.resolve()).replace("'", "''") + "'"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class BatchCursor:
    def __init__(self, path: Path):
        self.iterator = pq.ParquetFile(path).iter_batches(batch_size=8192)
        self.batch = None
        self.offset = 0

    def take(self, n: int) -> pa.Table:
        pieces = []
        remaining = n
        while remaining:
            if self.batch is None or self.offset == len(self.batch):
                self.batch = next(self.iterator)
                self.offset = 0
            width = min(remaining, len(self.batch) - self.offset)
            pieces.append(self.batch.slice(self.offset, width))
            self.offset += width
            remaining -= width
        return pa.Table.from_batches(pieces)

    def assert_exhausted(self) -> None:
        if self.batch is not None and self.offset != len(self.batch):
            raise RuntimeError('Chunk has surplus rows')
        try:
            next(self.iterator)
        except StopIteration:
            return
        raise RuntimeError('Chunk has surplus rows')


def write_chunk(con: duckdb.DuckDBPyConnection, columns: list[str], account: Path,
                gfp: Path, destination: Path) -> None:
    edge_cols = ', '.join(f'g."{x}"' for x in columns)
    outgoing = ', '.join(f'avg("{x}") AS "out_mean__{x}", max("{x}") AS "out_max__{x}"' for x in columns)
    incoming = ', '.join(f'avg("{x}") AS "in_mean__{x}", max("{x}") AS "in_max__{x}"' for x in columns)
    projected = ', '.join(f'o."out_mean__{x}", o."out_max__{x}", '
                          f'i."in_mean__{x}", i."in_max__{x}"' for x in columns)
    query = f'''WITH edge AS MATERIALIZED (
       SELECT m.src_vertex, m.dst_vertex, {edge_cols}
       FROM read_parquet({sql_path(gfp)}) AS g
       JOIN edge_ids AS m USING (txid)
     ), outgoing AS (
       SELECT src_vertex AS vertex, {outgoing} FROM edge GROUP BY src_vertex
     ), incoming AS (
       SELECT dst_vertex AS vertex, {incoming} FROM edge GROUP BY dst_vertex
     )
     SELECT a.gfp_vertex, {projected}
     FROM read_parquet({sql_path(account)}) AS a
     LEFT JOIN outgoing AS o ON a.gfp_vertex=o.vertex
     LEFT JOIN incoming AS i ON a.gfp_vertex=i.vertex
     ORDER BY a.gfp_vertex'''
    con.execute(f'COPY ({query}) TO {sql_path(destination)} (FORMAT PARQUET, COMPRESSION ZSTD)')


def build(out: Path, chunk_size: int) -> dict:
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite {out}')
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive')
    source_manifest = SOURCE_DIR / 'manifest.json'
    run = json.loads(source_manifest.read_text())
    if run.get('scope') != 'full' or run.get('snapml_version') != '1.17.2':
        raise ValueError('Unexpected source run/version')
    start = run['target_start_inclusive']
    end = run['target_end_exclusive']
    if start != '2022-09-02 00:00:00' or end != '2022-09-18 16:19:00':
        raise ValueError('Unapproved observation scope')
    gfp = SOURCE_DIR / 'transaction_gfp.parquet'
    mapping = SOURCE_DIR / 'transaction_mapping.parquet'
    account = SOURCE_DIR / 'account_mapping.parquet'
    names = pq.ParquetFile(gfp).schema_arrow.names
    raw_features = ['raw_gfp_minute', 'amount_relative_log1p'] + [f'gfp_f{i:04d}' for i in range(237)]
    if names != ['txid'] + raw_features:
        raise ValueError('Source GFP schema changed')
    if len(EXCLUDED) != 24 or not set(EXCLUDED) <= set(raw_features):
        raise ValueError('Exclusion policy is invalid')
    retained = [x for x in raw_features if x not in EXCLUDED]
    feature_columns = [prefix + name for name in retained for prefix in PREFIXES]
    if len(retained) != 215 or len(feature_columns) != 860:
        raise ValueError('Unexpected retained feature width')
    if any(name in feature_columns for name in EXCLUDED):
        raise ValueError('Raw excluded column remains')
    if any(prefix + name in feature_columns for prefix in PREFIXES for name in EXCLUDED):
        raise ValueError('Derivative of excluded column remains')

    with tempfile.TemporaryDirectory(prefix='amlworld_gfp_account_', dir='/tmp') as tmp_name:
        tmp = Path(tmp_name)
        con = duckdb.connect()
        con.execute('SET threads=2')
        con.execute("SET memory_limit='2GB'")
        con.execute(f'SET temp_directory={sql_path(tmp / "duckdb_spill")}')
        con.execute(f'''CREATE TEMP TABLE edge_ids AS
            SELECT txid, gfp_source_vertex AS src_vertex,
                   gfp_target_vertex AS dst_vertex, minute
            FROM read_parquet({sql_path(mapping)})''')
        measured = con.execute('''SELECT count(*), min(minute), max(minute),
            count(*) FILTER (WHERE minute < ? OR minute >= ?),
            count(DISTINCT src_vertex), count(DISTINCT dst_vertex)
            FROM edge_ids''', [start, end]).fetchone()
        if measured[0] != run['target_rows'] or measured[3] != 0:
            raise ValueError(f'Target mapping outside frozen observation scope: {measured}')
        joined = con.execute(f'''SELECT count(*) FROM read_parquet({sql_path(gfp)}) AS g
            JOIN edge_ids AS m USING (txid)''').fetchone()[0]
        if joined != measured[0]:
            raise ValueError('Aggregation input does not cover every target transaction')
        active = con.execute('''SELECT count(*) FROM (
              SELECT src_vertex AS vertex FROM edge_ids
              UNION SELECT dst_vertex AS vertex FROM edge_ids)''').fetchone()[0]
        account_table = pq.read_table(account, columns=['account_key', 'gfp_vertex'])
        keys = account_table['account_key']
        vertices = account_table['gfp_vertex'].to_numpy()
        account_count = len(keys)
        if account_count != len(vertices) or not np.array_equal(vertices, np.arange(1, account_count + 1)):
            raise ValueError('Frozen account universe is not contiguous/sorted')
        if active > account_count:
            raise ValueError('More active vertices than mapped accounts')
        chunk_files = []
        for i in range(0, len(retained), chunk_size):
            subset = retained[i:i + chunk_size]
            path = tmp / f'chunk_{i // chunk_size:03d}.parquet'
            write_chunk(con, subset, account, gfp, path)
            pf = pq.ParquetFile(path)
            if pf.metadata.num_rows != account_count:
                raise ValueError('Account disappeared during chunk aggregation')
            chunk_files.append(path)
            print(f'AGGREGATED {min(i + chunk_size, len(retained))}/{len(retained)} raw columns', flush=True)
        con.close()

        cursors = [BatchCursor(path) for path in chunk_files]
        result_tmp = tmp / 'account_gfp.parquet'
        writer = None
        available = datetime.fromisoformat(end)
        try:
            for start_row in range(0, account_count, 8192):
                n = min(8192, account_count - start_row)
                arrays = [keys.slice(start_row, n), pa.array([available] * n, type=pa.timestamp('ns'))]
                columns = ['account_id', 'feature_available_at']
                expected_vertices = np.arange(start_row + 1, start_row + n + 1)
                for cursor in cursors:
                    block = cursor.take(n)
                    if not np.array_equal(block['gfp_vertex'].to_numpy(), expected_vertices):
                        raise ValueError('Chunk account order/key mismatch')
                    for name in block.column_names[1:]:
                        columns.append(name)
                        arrays.append(block[name])
                if columns != ['account_id', 'feature_available_at'] + feature_columns:
                    raise ValueError('Final projection feature order changed')
                table = pa.Table.from_arrays(arrays, names=columns)
                if writer is None:
                    writer = pq.ParquetWriter(result_tmp, table.schema, compression='zstd', use_dictionary=False)
                writer.write_table(table)
            for cursor in cursors:
                cursor.assert_exhausted()
        finally:
            if writer is not None:
                writer.close()
        output_schema = pq.ParquetFile(result_tmp)
        if output_schema.metadata.num_rows != account_count or output_schema.schema_arrow.names != ['account_id', 'feature_available_at'] + feature_columns:
            raise ValueError('Final Parquet metadata/schema mismatch')
        check = duckdb.connect()
        check.execute('SET threads=2')
        validation = check.execute(f'''SELECT count(*), count(DISTINCT account_id),
           count(*) FILTER (WHERE account_id IS NULL),
           count(*) FILTER (WHERE feature_available_at IS NULL OR feature_available_at != ?),
           count(*) FILTER (WHERE "out_mean__raw_gfp_minute" IS NULL),
           count(*) FILTER (WHERE "in_mean__raw_gfp_minute" IS NULL),
           count(*) FILTER (WHERE "out_mean__raw_gfp_minute" IS NULL AND "in_mean__raw_gfp_minute" IS NULL)
           FROM read_parquet({sql_path(result_tmp)})''', [end]).fetchone()
        check.close()
        expected = (account_count, account_count, 0, 0,
                    account_count - measured[4], account_count - measured[5], account_count - active)
        if validation != expected:
            raise ValueError(f'Output key/missingness validation failed: {validation} != {expected}')
        manifest = {
            'status': 'complete',
            'source_manifest': str(source_manifest),
            'source_manifest_sha256': sha256(source_manifest),
            'source_transaction_gfp': str(gfp),
            'source_transaction_mapping': str(mapping),
            'source_account_mapping': str(account),
            'account_aggregation_reference': 'src/gfp_account_projection_baseline.py RoleAggregator: outgoing/incoming mean and max; the original account-level projection final B/C GFP projection',
            'missingness_override': 'No activity in a direction -> all that direction’s mean/max fields NULL; no zero fill or row deletion.',
            'input_target_rows_used': measured[0],
            'input_joined_rows': joined,
            'target_minute_min': str(measured[1]),
            'target_minute_max': str(measured[2]),
            'target_outside_scope_rows': measured[3],
            'observation_start_inclusive': start,
            'observation_end_exclusive': end,
            'warmup_policy': 'Sep 1 warmup influenced frozen GFP state but is not aggregated as a target transaction.',
            'feature_available_at': end,
            'feature_available_at_policy': 'Full target-window account projection is usable only at/after exclusive observation end; earlier candidate cutoffs require an independently scoped projection.',
            'account_rows': account_count,
            'accounts_with_outgoing_target_edges': measured[4],
            'accounts_with_incoming_target_edges': measured[5],
            'accounts_with_any_target_edges': active,
            'accounts_with_no_target_edges': account_count - active,
            'output_key_null_count': validation[2],
            'output_key_duplicate_count': validation[0] - validation[1],
            'output_availability_invalid_count': validation[3],
            'output_outgoing_missing_count': validation[4],
            'output_incoming_missing_count': validation[5],
            'output_all_features_missing_count': validation[6],
            'excluded_raw_columns': list(EXCLUDED),
            'excluded_derived_columns': [prefix + x for x in EXCLUDED for prefix in PREFIXES],
            'excluded_raw_or_derived_columns_remaining': [],
            'retained_transaction_numeric_columns': retained,
            'retained_transaction_numeric_count': len(retained),
            'feature_columns': feature_columns,
            'feature_count': len(feature_columns),
            'table_columns': ['account_id', 'feature_available_at'] + feature_columns,
            'account_id_is_model_feature': False,
            'feature_available_at_is_model_feature': False,
            'label_columns_used': False,
            'candidate_join': {'status': 'not_attempted_final_candidates_unavailable',
                'required': ['final frozen candidate file with one account_id per row',
                             'observation_start and observation_end matching this full target window',
                             'final candidate manifest; Context table for Proposed',
                             'truth and evaluation split supplied separately before any training']},
            'model_view_loader': 'src/shared_gfp_model_views.py',
            'output_file': 'account_gfp.parquet',
            'output_bytes': result_tmp.stat().st_size,
            'output_sha256': sha256(result_tmp),
        }
        manifest_tmp = tmp / 'manifest.json'
        manifest_tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
        out.mkdir(parents=True, exist_ok=False)
        os.replace(result_tmp, out / 'account_gfp.parquet')
        os.replace(manifest_tmp, out / 'manifest.json')
        return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--chunk-size', type=int, default=8)
    args = parser.parse_args()
    result = build(args.outdir.resolve(), args.chunk_size)
    print(json.dumps({k: result[k] for k in ('account_rows', 'feature_count', 'input_target_rows_used',
          'accounts_with_no_target_edges', 'feature_available_at', 'output_bytes', 'output_sha256')}, indent=2))


if __name__ == '__main__':
    main()
