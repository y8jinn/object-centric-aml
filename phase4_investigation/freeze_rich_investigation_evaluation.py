"""Freeze priority, technical pilot and evidence evaluation before paid generations."""

import hashlib, json
from collections import Counter
from pathlib import Path
import jsonschema

R = Path(__file__).resolve().parents[1]
F = R / 'outputs/amlworld_rich_process_investigation_frozen_v4'
A = R / 'outputs/amlworld_rich_process_investigation_final_audit_v1'
O = R / 'outputs/amlworld_rich_investigation_live_contract_v1'


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_text())


def save(p, x):
    p.write_text(
        json.dumps(x, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n'
    )


assert not O.exists()
for base in (F, A):
    for name, h in read(base / 'SHA256.json').items():
        assert sha(base / name) == h, name
audit = read(A / 'AUDIT.json')
assert (
    audit['cases'] == 48
    and audit['paired_requests'] == 96
    and audit['common_ledger_context_exact']
    and audit['api_calls'] == 0
)
roster = read(F / 'custodian_only/ROSTER.json')
assert len(roster) == 48
groups = ('NEW_M3', 'M0_ONLY', 'BOTH_TOP', 'BOTH_OUT')
assert Counter(x['selection_group'] for x in roster) == {g: 12 for g in groups}
pilot = []
for g in groups:
    z = sorted(
        (x for x in roster if x['selection_group'] == g),
        key=lambda x: (x['boundary_distance'], x['m0_rank'], x['m3_rank'], x['account_id']),
    )
    pilot.extend(x['runtime_id'] for x in z[:2])
assert len(set(pilot)) == 8
remaining = sorted(x['runtime_id'] for x in roster if x['runtime_id'] not in set(pilot))
plan = [
    {'case': c, 'arm': a, 'stage': stage}
    for stage, ids in ((1, pilot), (2, remaining))
    for c in ids
    for a in ('B', 'C')
]
assert len(plan) == 96 and len({(x['case'], x['arm']) for x in plan}) == 96
schema = read(F / 'OUTPUT_SCHEMA.json')
jsonschema.Draft202012Validator.check_schema(schema)
metadata = {(x['case_id'], x['arm']): x for x in read(F / 'REQUESTS.json')}
assert len(metadata) == 96
for x in plan:
    p = F / 'requests' / x['case'] / (x['arm'] + '.json')
    m = metadata[(x['case'], x['arm'])]
    assert sha(p) == m['sha256'] and m['under_local_limit']
    v = read(p)
    assert (
        v['model'] == 'gpt-5.2-2025-12-11'
        and v['reasoning'] == {'effort': 'medium'}
        and v['max_output_tokens'] == 8192
        and v['store'] is False
        and v['text']['format']['schema'] == schema
    )
    x['request_sha256'] = sha(p)
    x['estimated_input_tokens'] = m['estimated_input_tokens']
baselines = {
    arm: [
        {'case': x['runtime_id'], 'score': x['PRIMARY_' + arm]}
        for x in sorted(roster, key=lambda z: (-z['PRIMARY_' + arm], z['runtime_id']))
    ]
    for arm in ('M0', 'M3_rich')
}
contract = {
    'scope': '48 repeatedly exposed HI-Small development accounts; not independent or real crime detection; no label access in this execution',
    'model': 'gpt-5.2-2025-12-11',
    'reasoning': 'medium',
    'output_max': 8192,
    'no_retries': True,
    'independent_sessions': True,
    'pilot_rule': 'two accounts per rank-defined group by frozen boundary_distance, M0 rank, M3 rank, account ID; B and C each once',
    'pilot_gate': '16/16 responses HTTP success, completed, parseable JSON, exact schema, case match, 6 unique Q IDs and finite 0..100 priority. Wrong factual answers or citation IDs are model outcomes, not silent repairs or design changes. Technical failure stops remaining 80.',
    'scope_citations': 'separately record invalid/missing scope and domain TX citations; scope-only failure never automatically disqualifies a structurally valid priority score',
    'primary_outcomes': {
        'material_evidence_error': 'M1/M2 fact distortion used as suspicion or unsupported exclusion; numerator count of responses with >=1 such error; denominator semantically assessable responses; N/A separately',
        'valid_evidence_retention': 'among oracle-verified materially relevant evidence opportunities determined before paired comparisons, proportion actually preserved and correctly limited in final investigation; report opportunity and response denominators; not-addressed separately',
        'unsupported_suspicion': 'responses adopting unproven or contradicted suspicious allegation as established / semantically assessable responses; hypotheses explicitly qualified are not automatic errors',
        'counter_evidence_handling': 'PASS/PARTIAL/FAIL/NOT_ASSESSABLE; denominator applicable response opportunities and status counts',
        'investigation_action_quality': 'PASS/PARTIAL/FAIL/NOT_ASSESSABLE based on specific actionable checks matching remaining uncertainty and avoiding false premises; denominator applicable assessable responses',
    },
    'secondary': 'Q1–Q6 exact ledger oracle factual verdict accuracy and citation patterns, separately from semantic metrics',
    'blinding': 'semantic review single response with underlying case ledger and immutable oracle only, redact arm and exclude other response; condition inference via representation remains possible; freeze individual review records before arm mapping; label any automated review honestly',
    'priority': (
        'score structurally valid iff completed JSON, correct case, finite numeric priority '
        '0..100; rank eligibility does not depend on scope citation or semantic validity. '
        'All-48 official only if each condition has 48 valid scores; otherwise per-arm and '
        'common-valid matched subset are exploratory, no invented values. Evidence eligibility'
        ' reported separately. With >=20 valid, top10 by (-score, runtime_id); bottom10 by '
        '(score,runtime_id) after excluding top10. Baselines M0/M3-rich ranked over identical '
        'subset and frozen. Scores are not probabilities and not combined with Phase3.'
    ),
    'labels': 'NO AML LABELS in this run. Only after frozen raw, decision rules and review, and separate user authorization, evaluate synthetic account labels; compare top/bottom, selection new/lost/net versus frozen same 48.',
    'pilot_performance': 'do not select or modify prompt using outcomes',
    'inputs_sha256': sha(F / 'SHA256.json'),
    'schema_sha256': sha(F / 'OUTPUT_SCHEMA.json'),
    'automated_scorer_sha256': sha(R / 'src/score_rich_investigation.py'),
    'code_sha256': sha(Path(__file__)),
    'semantic_review': 'PENDING_REVIEW until actual independent individual review',
    'api_calls': 0,
    'labels_read': False,
}
O.mkdir()
save(O / 'CONTRACT.json', contract)
save(O / 'EXECUTION_PLAN_CUSTODIAN_ONLY.json', plan)
save(O / 'BASELINE_48_CUSTODIAN_ONLY.json', baselines)
save(O / 'SHA256.json', {p.name: sha(p) for p in O.iterdir() if p.is_file()})
print(
    json.dumps(
        {
            'status': 'FROZEN',
            'stage1_cases': pilot,
            'stage1_requests': 16,
            'stage2_requests': 80,
            'api_calls': 0,
            'labels_read': False,
            'contract_sha256': sha(O / 'CONTRACT.json'),
        },
        indent=2,
    )
)
