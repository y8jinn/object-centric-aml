#!/usr/bin/env python3
"""Prepare raw-only investigation requests without accessing targets or invoking APIs."""
import collections
import copy
import hashlib
import json
from pathlib import Path

import tiktoken

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
ENC = tiktoken.get_encoding('o200k_base')

def js(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(',', ':'))

def sha(v):
    return hashlib.sha256(v).hexdigest()

def load(p):
    return json.loads(p.read_text())

def write(p, o):
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        raise FileExistsError(p)
    p.write_text(json.dumps(o, ensure_ascii=False, indent=2, sort_keys=True) + '\n')

def tokens(s):
    return len(ENC.encode(s, disallowed_special=()))

rows = []
checks = collections.Counter()
for kind, pattern in [('fanin', 'outputs/amlworld_rich_process_investigation_frozen_v4/requests/*/B.json'),
                      ('cycle', 'outputs/amlworld_cycle12_four_strata_wire_preflight_v1/requests/*_B.json')]:
    files = sorted(ROOT.glob(pattern))
    assert len(files) == {'fanin': 48, 'cycle': 28}[kind]
    for bpath in files:
        cpath = bpath.with_name('C.json' if kind == 'fanin' else bpath.name.replace('_B.json', '_C.json'))
        b, c = load(bpath), load(cpath)
        bi, ci = json.loads(b['input']), json.loads(c['input'])
        common = bi['common']
        assert common == ci['common'], str(bpath)
        raw = copy.deepcopy(common)
        case = raw['case_id']
        body = copy.deepcopy(b)
        if kind == 'fanin':
            for k in ('phase3', 'e1_e3'):
                del raw[k]
            scope = raw['ledger_scope']
            raw['ledger_scope'] = {
                'scope_id': scope['scope_id'],
                'direct_focal_transactions': scope['all_direct_focal'],
                'other_transactions': 'Additional rows are an existing selected subset, not complete counterparty histories; absence from these rows does not establish absence from the ledger.',
                'same_minute': 'Transactions recorded in the same minute have no known strict order.'
            }
            needle = 'The prior M0 score is a fixed reference; do not infer hidden labels or compare with unseen accounts.'
            assert needle in body['instructions']
            body['instructions'] = body['instructions'].replace(needle, 'Do not infer hidden labels or compare with unseen accounts.')
            assert raw['transactions'] == common['transactions']
            assert raw['documented_owners'] == common['documented_owners']
            assert raw['claims'] == common['claims']
            tx_count = len(raw['transactions']['rows'])
        else:
            del raw['cycle_context_11']
            del raw['structural_3hop_route_sources']
            txs = raw['ledger_physical_transactions']
            for row in txs:
                del row['relative_received_amount_log1p']
            expected = [{k:v for k,v in x.items() if k != 'relative_received_amount_log1p'} for x in common['ledger_physical_transactions']]
            assert txs == expected
            assert raw['documented_ownership'] == common['documented_ownership']
            old = raw['observation_scope']
            raw['observation_scope'] = {
                'scope_id': old['scope_id'],
                'ledger_start_inclusive': old['ledger_start_inclusive'],
                'ledger_end_exclusive': old['ledger_end_exclusive'],
                'target_window_start_inclusive': old['target_window_start_inclusive'],
                'same_minute': old['same_minute'],
                'scope_interpretation': 'These transaction rows are an existing selected subset. Other transactions and complete account-wide histories are not guaranteed; absence from the subset does not establish absence from the ledger.'
            }
            tx_count = len(txs)
        body['input'] = js({'common': raw})
        assert body['model'] == 'gpt-5.2-2025-12-11'
        assert body['reasoning'] == {'effort':'medium'} and body['max_output_tokens'] == 8192
        assert body['text'] == b['text']
        serial = js(body).lower()
        for banned in ('is laundering', 'is_laundering', 'patterns.txt', 'relative_received_amount_log1p', 'cycle_context_11', 'e1_e3', 'phase3'):
            assert banned not in serial, (kind, case, banned)
        dest = OUT/'requests'/kind/(case+'.json')
        write(dest, body)
        wire = dest.read_bytes()
        rows.append({'type':kind, 'case_id':case, 'transactions':tx_count, 'input_tokens_estimate':tokens(js(body)), 'source_b':str(bpath.relative_to(ROOT)), 'source_b_sha256':sha(bpath.read_bytes()), 'source_c_sha256':sha(cpath.read_bytes()), 'request':str(dest.relative_to(OUT)), 'request_sha256':sha(wire)})
        checks[kind+'_paired_common_equal'] += 1
        checks[kind+'_raw_tx_and_owner_equal'] += 1
        checks[kind+'_output_contract_equal'] += 1

counts = {kind: [x['input_tokens_estimate'] for x in rows if x['type']==kind] for kind in ('fanin','cycle')}
tot = sum(sum(x) for x in counts.values())
summary = {'cases':len(rows), 'checks':dict(checks), 'generation_input_tokens_estimate':tot,
           'generation_input_by_type':{k:{'min':min(v),'max':max(v),'total':sum(v)} for k,v in counts.items()},
           'generation_context_limit':400000, 'generation_max_output_per_request':8192,
           'review_context_limit':1050000, 'review_max_output_per_request':16384,
           'review_input_cost_note':'estimate separately from actual blind reference packets plus output allowance; not measured here',
           'tokenizer':'o200k_base approximation; API message overhead excluded',
           'no_api_calls':True, 'label_access':False, 'pattern_access':False}
write(OUT/'REQUEST_MANIFEST.json',rows)
write(OUT/'OFFLINE_VALIDATION.json',summary)
print(json.dumps(summary,ensure_ascii=False,indent=2))
