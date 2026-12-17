#!/usr/bin/env python3
"""Build evaluator-only AMLworld truth tables; never import from runtime adapters."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/amlworld/HI-Small_Trans.csv'
PATTERNS = ROOT / 'data/amlworld/HI-Small_Patterns.txt'
PROJECTED = ROOT / 'outputs/amlworld_feasibility_poc/transactions_projected.parquet'
OUT = ROOT / 'outputs/amlworld_evaluation_truth_v1'


def pattern_rows():
    by_record = defaultdict(list)
    block = None
    number = 0
    with PATTERNS.open(newline='') as f:
        for source_line, raw in enumerate(f, 1):
            line = raw.strip()
            if line.startswith('BEGIN LAUNDERING ATTEMPT'):
                number += 1
                block = (number, line)
            elif line.startswith('END LAUNDERING ATTEMPT'):
                block = None
            elif line:
                if block is None:
                    raise ValueError(f'Pattern row outside block: {source_line}')
                record = tuple(next(csv.reader([raw])))
                if len(record) != 11:
                    raise ValueError(f'Unexpected Pattern record: {source_line}')
                by_record[record].append({'pattern_id': number,
                                          'pattern_description': block[1],
                                          'pattern_file_line': source_line})
    return by_record, number


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    patterns, block_count = pattern_rows()
    matches = defaultdict(list)
    with RAW.open(newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        if len(header) != 11 or header[-1] != 'Is Laundering':
            raise ValueError('Unexpected raw transaction schema')
        for txid, record in enumerate(reader, 2):
            key = tuple(record)
            if key in patterns:
                matches[key].append(txid)
    indexed, ambiguous = [], []
    for key, refs in patterns.items():
        txids = matches.get(key, [])
        if len(txids) == 1 and len(refs) == 1:
            indexed.append({'txid': txids[0], **refs[0]})
        else:
            ambiguous.append({'source_pattern_lines': [r['pattern_file_line'] for r in refs],
                              'matched_txids': txids,
                              'reason': 'missing_or_nonunique_exact_row_match'})
    pd.DataFrame(indexed, columns=['txid', 'pattern_id', 'pattern_description',
                                   'pattern_file_line']).to_parquet(OUT / 'pattern_truth.parquet', index=False)
    pd.DataFrame(ambiguous, columns=['source_pattern_lines', 'matched_txids', 'reason']).to_parquet(
        OUT / 'pattern_match_ambiguity.parquet', index=False)
    con = duckdb.connect()
    source = str(PROJECTED).replace("'", "''")
    target = str((OUT / 'transaction_truth.parquet').resolve()).replace("'", "''")
    con.execute(f"COPY (SELECT txid, label AS is_laundering FROM read_parquet('{source}')) "
                f"TO '{target}' (FORMAT PARQUET)")
    truth_count = con.execute(f"SELECT count(*) FROM read_parquet('{target}')").fetchone()[0]
    con.close()
    manifest = {'role': 'evaluator_only', 'source_transaction_rows': truth_count,
                'pattern_blocks': block_count, 'pattern_txid_rows': len(indexed),
                'ambiguous_pattern_records': len(ambiguous),
                'runtime_ocel_graph_context_access': False,
                'mapping': 'exact 11-field original transaction row to physical CSV line txid; '
                           'ambiguous matches excluded from pattern_truth'}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest), flush=True)


if __name__ == '__main__':
    main()
