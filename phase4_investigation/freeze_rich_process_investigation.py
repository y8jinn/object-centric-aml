"""Lossless table formatting and final freeze after independent label-blind audit."""

import hashlib, json
from collections import Counter
from pathlib import Path
import pandas as pd, tiktoken

R = Path(__file__).resolve().parents[1]
B = R / 'outputs/amlworld_rich_process_investigation_offline_v2'
A = R / 'outputs/amlworld_rich_process_investigation_independent_audit_v2'
S = R / 'outputs/amlworld_rich_process_investigation_selection_v2'
O = R / 'outputs/amlworld_rich_process_investigation_frozen_v3'


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for z in iter(lambda: f.read(1 << 20), b''):
            h.update(z)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_text())


def dump(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(x, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n'
    )


def canon(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def dig(x):
    return hashlib.sha256(canon(x).encode()).hexdigest()


def table(rows):
    if not rows:
        return {'columns': [], 'rows': []}
    keys = sorted(rows[0])
    assert all(sorted(r) == keys for r in rows)
    return {'columns': keys, 'rows': [[r[k] for k in keys] for r in rows]}


def untab(t):
    return [dict(zip(t['columns'], r)) for r in t['rows']]


assert not O.exists()
for p, h in read(B / 'SHA256.json').items():
    assert sha(B / p) == h, p
audit = read(A / 'AUDIT.json')
assert (
    audit['cases'] == 48
    and not audit['Q1_reconstructed_selected_transitions_errors']
    and audit['source_direct_ledger'] == 'PASS'
    and audit['documented_ownership'] == 'PASS'
)
oldoracle = read(B / 'evaluator_only/ORACLE.json')
oldman = read(B / 'REQUESTS.json')
assert len(oldman) == 96
schema = read(B / 'OUTPUT_SCHEMA.json')
claims = schema['properties']['claims']['items']
claims['properties']['scope_ids'] = {'type': 'array', 'items': {'type': 'string'}}
claims['required'].append('scope_ids')
oldroster = read(B / 'custodian_only/ROSTER.json')
source = read(S / 'MANIFEST.json')
enc = tiktoken.get_encoding('o200k_base')
O.mkdir()
(O / 'requests').mkdir()
(O / 'evaluator_only').mkdir()
(O / 'custodian_only').mkdir()
records = []
oracle = {}
fair = []
for p in sorted((B / 'requests').glob('*/B.json')):
    case = p.parent.name
    b = read(p)
    c = read(p.parent / 'C.json')
    oldb = json.loads(b['input'])
    oldc = json.loads(c['input'])
    assert oldb['common'] == oldc['common']
    original = oldb['common']
    common = json.loads(canon(original))
    common['ledger_scope']['scope_id'] = 'SCOPE-' + case
    for field in ('transactions', 'documented_owners'):
        raw = common[field]
        common[field] = table(raw)
        assert untab(common[field]) == raw
    raw = common['e1_e3']['witness_txids']
    common['e1_e3']['witness_txids'] = table(raw)
    assert untab(common['e1_e3']['witness_txids']) == raw
    proc = oldc['rich_process_evidence']
    rich = json.loads(canon(proc))
    rawtrans = rich['role_transition_witnesses']
    ledger = {int(x['txid']): x for x in original['transactions']}
    for x in rawtrans:
        assert (
            x.pop('from_minute') == ledger[int(x['from_txid'])]['minute']
            and x.pop('to_minute') == ledger[int(x['to_txid'])]['minute']
        )
    for field in (
        'role_transition_witnesses',
        'executions',
        'anchor_coverage_status',
        'repeated_structure_witnesses',
    ):
        raw = rich[field]
        rich[field] = table(raw)
        assert untab(rich[field]) == raw
    # Timestamp fields removed from role rows are still present exactly in the common ledger.
    rebuilt = untab(rich['role_transition_witnesses'])
    for x in rebuilt:
        x['from_minute'] = ledger[int(x['from_txid'])]['minute']
        x['to_minute'] = ledger[int(x['to_txid'])]['minute']
    assert rebuilt == proc['role_transition_witnesses']
    instructions = (
        b['instructions']
        + ' Tables use a columns array and rows arrays: each value corresponds to the named column. Role transition TX times are in the common ledger. The single scope_id identifies only the declared observation scope; a scope citation does not establish unobserved history.'
    )
    local = []
    for arm, req in [('B', b), ('C', c)]:
        req['instructions'] = instructions
        req['text']['format']['schema'] = schema
        payload = (
            {'common': common} if arm == 'B' else {'common': common, 'rich_process_evidence': rich}
        )
        req['input'] = canon(payload)
        dest = O / 'requests' / case / (arm + '.json')
        dump(dest, req)
        tok = len(enc.encode(canon(req)))
        local.append(tok)
        records.append(
            {
                'case_id': case,
                'arm': arm,
                'input_tokens_estimate': tok,
                'request_sha256': sha(dest),
                'common_sha256': dig(common),
                'fits_100000_local': tok + 8192 + 512 <= 100000,
            }
        )
    o = json.loads(canon(oldoracle[case]))
    o['scope_id'] = 'SCOPE-' + case
    o['original_common_sha256'] = o['context_common_sha256']
    o['context_common_sha256'] = dig(common)
    # Sender-account evidence for documented ownership claims must point to anchor TXs.
    executions = proc['executions']
    o['objective_evidence']['Q3_anchor_tx_by_sender'] = {
        a: sorted(
            [
                int(w['anchor_txid'])
                for w in executions
                if ledger[int(w['anchor_txid'])]['source'] == a
            ]
        )
        for group in o['objective_evidence']['Q3_documented_owner_to_accounts'].values()
        for a in group
    }
    oracle[case] = o
    fair.append(
        {
            'case_id': case,
            'common_sha256': dig(common),
            'B_C_common_equal': True,
            'all_tx_and_ownership_rows_roundtrip': True,
            'all_C_witnesses_roundtrip': True,
            'B_tokens': local[0],
            'C_tokens': local[1],
        }
    )
assert len(records) == 96 and len(oracle) == 48
dump(O / 'custodian_only/ROSTER.json', oldroster)
dump(O / 'evaluator_only/ORACLE.json', oracle)
dump(O / 'OUTPUT_SCHEMA.json', schema)
dump(O / 'REQUESTS.json', records)
dump(O / 'FAIRNESS.json', fair)
qcounts = {
    q: dict(Counter(x['verdicts'][q] for x in oracle.values()))
    for q in ('Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'Q6')
}
counts = pd.DataFrame(records).groupby('arm').input_tokens_estimate.sum().to_dict()
maxs = pd.DataFrame(records).groupby('arm').input_tokens_estimate.max().to_dict()
base = sum(counts.values()) * 1.75 / 1e6
budget = {
    'input_token_method': 'o200k_base complete serialized JSON including schema; 512 reserve; not billed usage',
    'local_max_total_tokens_each_arm': 100000,
    'reason_for_local_cap': 'full ledger and witness retained; v1 60000 preflight overflowed; same 100000 cap for both arms, chosen offline without labels; below published 400000 model context',
    'input_tokens_sum': counts,
    'input_tokens_max': maxs,
    'overflow': [x for x in records if not x['fits_100000_local']],
    'max_output_tokens': 8192,
    'uncached_input_usd': base,
    'output_1500_total_usd': base + 96 * 1500 * 14 / 1e6,
    'output_3000_total_usd': base + 96 * 3000 * 14 / 1e6,
    'max_8192_total_usd': base + 96 * 8192 * 14 / 1e6,
    'unit_price_usd_per_million': {'input': 1.75, 'output_including_reasoning': 14},
    'price_source': 'https://developers.openai.com/api/docs/models/gpt-5.2',
    'caveat': 'token estimate not a guaranteed charge upper bound; output includes reasoning; no provision for retries or separate semantic review; project availability and billing unverified',
    'api_calls': 0,
}
dump(O / 'TOKEN_COST_PREFLIGHT.json', budget)
rubric = {
    'unit': 'claim for objective accuracy; response for material evidence errors; matched case for paired contrasts',
    'structural': 'check JSON schema, six unique claim IDs, source TX and declared scope IDs; verdict agreement only against evaluator_only; unsupported/partial inputs remain explicitly separate; no label or model response in oracle',
    'evidence': (
        'Q1 at least one oracle prior/anchor TX pair; Q2 shared outbound and at least 2 '
        'distinct inbound anchor TXs; Q3 2 anchor TXs from different sender accounts with same'
        ' documented entity; Q5 both exact recurrence anchor TXs; Q6 any FX TX; Q4 no TX proof'
        ' of same funds. For negative or UNKNOWN verdict, evidence may be empty only when an '
        'accurate scope citation and limitations are supplied. Domain TX citation alone does '
        'not prove a factual claim.'
    ),
    'semantic_primary': (
        'Material Evidence Error Rate: M1 or M2 wrong transaction/role/temporal/owner/coverage'
        ' facts material to suspicion; count evaluable responses separately, report NA. M2 '
        'only when error is used in actual claim adoption/exclusion/next step. Unsupported '
        'Suspicion Rate: unsupported claim adopted as established suspicious evidence / '
        'evaluable responses; speculative language alone is not error.'
    ),
    'secondary': (
        'Valid Evidence Retention: material verified evidence retained / applicable valid '
        'evidence opportunities; Counter-Evidence Handling: PASS/PARTIAL/FAIL/NOT_ASSESSABLE '
        'given pre-existing applicable counterevidence; Next-Step Appropriateness '
        'PASS/PARTIAL/FAIL/NOT_ASSESSABLE after actual reason review; valid TX citation rate, '
        'scope accuracy, cost and review time; separate B/C by planned/completed/evaluable '
        'denominators.'
    ),
    'review': 'first individual blind packet verdicts and hash, then unblind B/C; local verification is AUTOMATED not independent human; possible presentation identifiability; M1/M2 and H2/H3 remain PENDING_REVIEW until actually reviewed.',
    'top_bottom': 'after response/rank/rule freeze use valid priority_score; top score desc and runtime_id asc, bottom score asc and runtime_id asc, require >=20 valid non-overlap per arm; separately phase3 top/bottom among same 48; no automatic combination of scores; evaluator-only development labels require separate approval; not independent, not real crime determination',
    'oracle_distribution': qcounts,
    'no_label_read': True,
}
dump(O / 'RUBRIC.json', rubric)
protocol = read(B / 'EVALUATION_PROTOCOL.json')
protocol['resource'] = (
    'both arms have identical raw transaction and owner tables, all available in input and zero tools; two conditions use identical 100000 local total token cap including 8192 output and 512 pad. v1 60000 cap preflight overflowed; compacted repeated tables without omitting facts and revised cap offline, no labels or output observed.'
)
protocol['output_schema'] = 'OUTPUT_SCHEMA.json; scope_ids permit valid negative-scope citations'
dump(O / 'EVALUATION_PROTOCOL.json', protocol)
status = {
    'cases': 48,
    'requests': 96,
    'same_common': all(x['B_C_common_equal'] for x in fair),
    'roundtrip_no_fact_loss': True,
    'all_82_C_features': True,
    'frozen_local_cap_100000_pass': not budget['overflow'],
    'independent_ledger_and_trace_audit': str((A / 'AUDIT.json').relative_to(R)),
    'structural_isomorphism_checks': audit['structural_recurrence_exact_isomorphism_checks'],
    'known_exposure_limitation': source['exposure_limit'],
    'semantic_review': 'NOT_STARTED',
    'new_aml_labels_read': False,
    'model_fits': 0,
    'api_calls': 0,
    'readiness': 'NEEDS_EXPOSURE_DEPENDENCY_AUDIT_AND_SCORER_REGRESSION',
}
dump(O / 'STATUS.json', status)
dump(
    O / 'SHA256.json', {str(p.relative_to(O)): sha(p) for p in sorted(O.rglob('*')) if p.is_file()}
)
print(json.dumps({'status': status, 'budget': budget, 'oracle_verdicts': qcounts}, indent=2))
