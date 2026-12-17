#!/usr/bin/env python3
"""Build paired AMLworld Baseline/Proposed inputs from one frozen account GFP table.

This is a preparation interface, not a trainer. It never runs GFP. Proposed is
made by appending same-account Context columns to the already written Baseline
view. Missing candidate/Context rows remain visible and fail closed.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GFP_DIR = ROOT / 'outputs/amlworld_gfp_account_safe_v1'
DEFAULT_OUT = ROOT / 'outputs/amlworld_phase3_shared_gfp_views_v1'
RESERVED = {'candidate_id', 'account_id', 'observation_start', 'observation_end',
            'feature_available_at'}


def sql_path(path: Path) -> str:
    return "'" + str(path.resolve()).replace("'", "''") + "'"


def quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def columns(path: Path) -> list[str]:
    if path.suffix.lower() != '.parquet':
        raise ValueError(f'Expected Parquet: {path}')
    return pq.ParquetFile(path).schema_arrow.names


def require_columns(actual: list[str], expected: set[str], label: str) -> None:
    missing = expected - set(actual)
    if missing:
        raise ValueError(f'{label} missing required columns: {sorted(missing)}')


def prepare_views(candidates: Path, context: Path, out: Path = DEFAULT_OUT,
                  gfp_dir: Path = DEFAULT_GFP_DIR) -> dict:
    candidates = candidates.resolve()
    context = context.resolve()
    out = out.resolve()
    gfp_dir = gfp_dir.resolve()
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite {out}')
    gfp_path = gfp_dir / 'account_gfp.parquet'
    manifest = json.loads((gfp_dir / 'manifest.json').read_text())
    if manifest.get('status') != 'complete' or manifest.get('account_id_is_model_feature') is not False:
        raise ValueError('GFP account source is not finalized')
    gcols = manifest['feature_columns']
    require_columns(columns(gfp_path), {'account_id', 'feature_available_at', *gcols}, 'GFP')
    ccols = columns(candidates)
    xcols = columns(context)
    require_columns(ccols, {'candidate_id', 'account_id', 'observation_start', 'observation_end'}, 'Candidates')
    require_columns(xcols, {'account_id', 'observation_start', 'observation_end', 'feature_available_at'}, 'Context')
    candidate_collisions = set(ccols) & (set(gcols) | {'gfp_feature_available_at', 'context_feature_available_at'})
    if candidate_collisions:
        raise ValueError(f'Candidate columns collide with model view columns: {sorted(candidate_collisions)}')
    context_features = [x for x in xcols if x not in RESERVED]
    if not context_features or set(context_features) & (set(gcols) | set(ccols)):
        raise ValueError('Missing or colliding Context feature columns')

    con = duckdb.connect()
    con.execute('SET threads=2')
    con.execute("SET memory_limit='2GB'")
    c = f'read_parquet({sql_path(candidates)})'
    g = f'read_parquet({sql_path(gfp_path)})'
    x = f'read_parquet({sql_path(context)})'
    candidate_count, distinct_candidates, null_candidate, null_account, scope_bad = con.execute(
        f'''SELECT count(*), count(DISTINCT candidate_id),
          count(*) FILTER (WHERE candidate_id IS NULL),
          count(*) FILTER (WHERE account_id IS NULL),
          count(*) FILTER (WHERE observation_start IS NULL OR observation_end IS NULL
             OR observation_start != CAST(? AS TIMESTAMP)
             OR observation_end != CAST(? AS TIMESTAMP))
          FROM {c}''', [manifest['observation_start_inclusive'],
                       manifest['observation_end_exclusive']]).fetchone()
    if not candidate_count or candidate_count != distinct_candidates or null_candidate or null_account or scope_bad:
        raise ValueError('Candidate IDs/accounts or observation scope invalid')
    missing_gfp, late_gfp = con.execute(f'''SELECT
        count(*) FILTER (WHERE g.account_id IS NULL),
        count(*) FILTER (WHERE g.feature_available_at > c.observation_end)
        FROM {c} c LEFT JOIN {g} g USING(account_id)''').fetchone()
    if missing_gfp or late_gfp:
        raise ValueError(f'Candidate/GFP join failed: missing={missing_gfp}, late={late_gfp}')
    x_count, x_distinct, x_nulls, x_scope_bad = con.execute(f'''SELECT
        count(*), count(DISTINCT account_id),
        count(*) FILTER (WHERE account_id IS NULL OR feature_available_at IS NULL),
        count(*) FILTER (WHERE observation_start != CAST(? AS TIMESTAMP)
          OR observation_end != CAST(? AS TIMESTAMP)
          OR feature_available_at > observation_end
          OR observation_start IS NULL OR observation_end IS NULL)
        FROM {x}''', [manifest['observation_start_inclusive'],
                     manifest['observation_end_exclusive']]).fetchone()
    if x_count != x_distinct or x_nulls or x_scope_bad:
        raise ValueError('Context key, scope or availability invalid')
    missing_context = con.execute(f'''SELECT count(*) FROM {c} c
        LEFT JOIN {x} x USING(account_id) WHERE x.account_id IS NULL''').fetchone()[0]
    if missing_context:
        raise ValueError(f'{missing_context} candidates lack same-account Context; no row will be silently dropped')

    with tempfile.TemporaryDirectory(prefix='amlworld_shared_gfp_', dir='/tmp') as tmp_name:
        tmp = Path(tmp_name)
        con.execute(f'SET temp_directory={sql_path(tmp / "duckdb_spill")}')
        baseline_tmp = tmp / 'baseline.parquet'
        proposed_tmp = tmp / 'proposed.parquet'
        candidate_fields = ', '.join(f'c.{quoted(name)}' for name in ccols)
        gfp_fields = ', '.join(f'g.{quoted(name)}' for name in gcols)
        baseline_query = f'''SELECT {candidate_fields},
            g.feature_available_at AS gfp_feature_available_at, {gfp_fields}
            FROM {c} c LEFT JOIN {g} g USING(account_id)
            ORDER BY c.candidate_id'''
        con.execute(f'COPY ({baseline_query}) TO {sql_path(baseline_tmp)} (FORMAT PARQUET, COMPRESSION ZSTD)')
        context_fields = ', '.join(f'x.{quoted(name)}' for name in context_features)
        proposed_query = f'''SELECT b.*, x.feature_available_at AS context_feature_available_at,
            {context_fields} FROM read_parquet({sql_path(baseline_tmp)}) b
            LEFT JOIN {x} x USING(account_id) ORDER BY b.candidate_id'''
        con.execute(f'COPY ({proposed_query}) TO {sql_path(proposed_tmp)} (FORMAT PARQUET, COMPRESSION ZSTD)')
        baseline_rows = pq.ParquetFile(baseline_tmp).metadata.num_rows
        proposed_rows = pq.ParquetFile(proposed_tmp).metadata.num_rows
        if baseline_rows != proposed_rows or baseline_rows != candidate_count:
            raise ValueError('Baseline/Proposed candidate rows differ')
        base_cols = columns(baseline_tmp)
        prop_cols = columns(proposed_tmp)
        if prop_cols != base_cols + ['context_feature_available_at'] + context_features:
            raise ValueError('Proposed did not preserve identical Baseline columns')
        result = {
            'status': 'complete',
            'candidate_rows': candidate_count,
            'baseline_rows': baseline_rows,
            'proposed_rows': proposed_rows,
            'same_candidate_order': True,
            'gfp_source': str(gfp_path),
            'gfp_feature_count': len(gcols),
            'gfp_feature_columns': gcols,
            'context_feature_count': len(context_features),
            'context_feature_columns': context_features,
            'observation_start': manifest['observation_start_inclusive'],
            'observation_end': manifest['observation_end_exclusive'],
            'gfp_recomputed': False,
            'proposed_row_filter_applied': False,
            'missing_candidates_or_context': 0,
            'model_training_performed': False,
        }
        (tmp / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        out.mkdir(parents=True, exist_ok=False)
        for name in ('baseline.parquet', 'proposed.parquet', 'manifest.json'):
            os.replace(tmp / name, out / name)
        con.close()
        return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gfp-dir', type=Path, default=DEFAULT_GFP_DIR)
    p.add_argument('--candidates', type=Path)
    p.add_argument('--context', type=Path)
    p.add_argument('--outdir', type=Path, default=DEFAULT_OUT)
    p.add_argument('--show-contract', action='store_true')
    args = p.parse_args()
    if args.show_contract:
        m = json.loads((args.gfp_dir / 'manifest.json').read_text())
        print(json.dumps({'shared_gfp': str((args.gfp_dir / 'account_gfp.parquet').resolve()),
                          'gfp_features': m['feature_count'],
                          'feature_available_at': m['feature_available_at'],
                          'candidate_join': m['candidate_join']}, ensure_ascii=False, indent=2))
        return
    if args.candidates is None or args.context is None:
        p.error('--candidates and --context are required to create paired model views')
    result = prepare_views(args.candidates, args.context, args.outdir, args.gfp_dir)
    print(json.dumps({k: result[k] for k in ('candidate_rows', 'baseline_rows',
          'proposed_rows', 'gfp_feature_count', 'context_feature_count')}, indent=2))


if __name__ == '__main__':
    main()
