#!/usr/bin/env python3
"""Reuse original paired packets and add only independently validated new cases."""
import csv, hashlib, json, shutil, sys
from collections import Counter
from pathlib import Path

R = Path(__file__).resolve().parents[1]
S = R / 'outputs/amlworld_cycle12_four_strata_selection_v2'
OLD = R / 'outputs/amlworld_cycle12_evidence_investigation_ready_offline_v3'
NEW = R / 'outputs/amlworld_cycle12_four_strata_new_ready_v1'
O = R / 'outputs/amlworld_cycle12_four_strata_investigation_v1'
FC = R / 'outputs/amlworld_rich_integrated_review_contract_v4'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def dump(p, v):
    p.write_text(
        json.dumps(v, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n'
    )


def freeze():
    assert not O.exists()
    assert (
        read(OLD / 'VALIDATION.json')['status'] == 'PASS_OFFLINE_ONLY'
        and read(NEW / 'VALIDATION.json')['status'] == 'PASS_OFFLINE_ONLY'
    )
    for n in ['EVALUATION_CONTRACT.json', 'OUTPUT_JSON_SCHEMA.json', 'BLIND_REVIEW_TEMPLATE.json']:
        assert (OLD / n).read_bytes() == (NEW / n).read_bytes(), n
    d = {
        'status': 'FOUR_STRATA_ASSEMBLY_FROZEN_BEFORE_COPY',
        'selection_sha256': sha(S / 'SHA256.json'),
        'selection_roster_sha256': sha(S / 'ROSTER_CUSTODIAN.json'),
        'existing_packet_hash_manifest': sha(OLD / 'SHA256.json'),
        'existing_validation_sha256': sha(OLD / 'VALIDATION.json'),
        'new_packet_hash_manifest': sha(NEW / 'SHA256.json'),
        'new_validation_sha256': sha(NEW / 'VALIDATION.json'),
        'fanin_evaluation_contract_sha256': sha(FC / 'CONTRACT.json'),
        'fanin_review_prompt_sha256': sha(FC / 'SYSTEM_PROMPT.txt'),
        'builder_sha256': sha(Path(__file__)),
        'scope': '2 process-only, 2 context-only, 12 both-top, 12 both-out; use exactly selected accounts; original model OOF, fold, K and no labels',
        'assembly': 'copy old B/C packet, oracle and reviewer reference byte-for-byte whenever already available; copy newly generated verified packet only for remaining accounts',
        'metrics': 'same six Fan-in evidence quality constructs, source verification and blinded review; Cycle variant question refers only to simple-cycle path signature, not full execution graph. Preserve existing Cycle B/C prompts and original common oracle contract.',
        'limitations': 'reused packets already freeze Cycle-adapted questions; exact transaction questions and valid-retention opportunity definitions are typology-specific, not identical numerical constructs to Fan-in Q1-Q6. Equal source and within-case opportunity standards remain. Human semantic material relevance must be assessed separately, not silently assumed.',
        'no_labels': True,
        'no_api': True,
        'no_training': True,
    }
    O.mkdir(mode=0o700)
    dump(O / 'CONTRACT.json', d)
    dump(O / 'CONTRACT_SHA256.json', {'CONTRACT.json': sha(O / 'CONTRACT.json')})
    print('FOUR-STRATA ASSEMBLY FROZEN', flush=True)


def build():
    assert not (O / 'MANIFEST.json').exists()
    d = read(O / 'CONTRACT.json')
    assert (
        sha(O / 'CONTRACT.json') == read(O / 'CONTRACT_SHA256.json')['CONTRACT.json']
        and sha(Path(__file__)) == d['builder_sha256']
    )
    assert (
        sha(S / 'SHA256.json') == d['selection_sha256']
        and sha(S / 'ROSTER_CUSTODIAN.json') == d['selection_roster_sha256']
        and sha(OLD / 'SHA256.json') == d['existing_packet_hash_manifest']
        and sha(NEW / 'SHA256.json') == d['new_packet_hash_manifest']
    )
    for folder in [S, OLD, NEW]:
        for n, h in read(folder / 'SHA256.json').items():
            assert sha(folder / n) == h, (folder, n)
    assert (
        sha(OLD / 'VALIDATION.json') == d['existing_validation_sha256']
        and sha(NEW / 'VALIDATION.json') == d['new_validation_sha256']
    )
    selected = read(S / 'ROSTER_CUSTODIAN.json')
    assert len(selected) == 28 and len({x['account_id'] for x in selected}) == 28
    for n in ['EVALUATION_CONTRACT.json', 'OUTPUT_JSON_SCHEMA.json', 'BLIND_REVIEW_TEMPLATE.json']:
        assert (OLD / n).read_bytes() == (NEW / n).read_bytes()
        shutil.copyfile(OLD / n, O / n)
    for n in ['requests', 'oracle', 'review_reference', 'examples']:
        (O / n).mkdir()
    sources = {True: OLD, False: NEW}
    rmap = {
        flag: {x['case_id']: x for x in read(folder / 'READINESS.json')}
        for flag, folder in sources.items()
    }
    rawroster = {
        flag: {x['case_id']: x for x in read(folder / 'ROSTER_CUSTODIAN.json')}
        for flag, folder in sources.items()
    }
    rows = []
    reference_instruction = None
    states = Counter()
    eligible = Counter()
    prior = Counter()
    for x in selected:
        case = x['case_id']
        reuse = x['reuses_previous_packet']
        src = sources[reuse]
        r = rmap[reuse][case]
        original = rawroster[reuse][case]
        assert (
            original['account_id'] == x['account_id']
            and original['strong_group'] == x['strong_group']
            and original['original_fold'] == x['original_fold']
        )
        for folder, name in [
            ('requests', case + '_B.json'),
            ('requests', case + '_C.json'),
            ('oracle', case + '.json'),
            ('review_reference', case + '.json'),
        ]:
            srcfile = src / folder / name
            dst = O / folder / name
            shutil.copyfile(srcfile, dst)
            assert sha(srcfile) == sha(dst)
        b = read(O / 'requests' / f'{case}_B.json')
        c = read(O / 'requests' / f'{case}_C.json')
        assert (
            b['input']['common'] == c['input']['common']
            and b['instructions'] == c['instructions']
            and b['output_contract'] == c['output_contract']
        )
        if reference_instruction is None:
            reference_instruction = (
                b['instructions'],
                b['output_contract'],
                b['model_planning_default'],
            )
        assert reference_instruction == (
            b['instructions'],
            b['output_contract'],
            b['model_planning_default'],
        )
        for k, v in c['input']['verified_process_evidence']['feature_states'].items():
            states[v] += 1
        for item in read(O / 'oracle' / f'{case}.json')['core_opportunities']:
            if item['applicable']:
                eligible[item['id']] += 1
        for z in original['known_prior_account_investigation_exposure']:
            prior[z] += 1
        rows.append(
            {
                **r,
                'selection_group': x['selection_group'],
                'original_fold': x['original_fold'],
                'reused_packet': reuse,
                'known_prior_account_investigation_exposure': original[
                    'known_prior_account_investigation_exposure'
                ],
                'other_prior_exposure': original['other_prior_exposure'],
            }
        )
    dump(O / 'ROSTER_CUSTODIAN.json', selected)
    dump(O / 'READINESS.json', rows)
    fields = [
        'case_id',
        'account_id',
        'strong_group',
        'original_fold',
        'selection_group',
        'reused_packet',
        'saved_paths',
        'common_tx',
        'incomplete_search',
        'feature_null_count',
        'core_opportunity_count',
        'B_tokens_approx',
        'C_tokens_approx',
        'B_status',
        'C_status',
        'other_prior_exposure',
    ]
    with (O / 'CASE_READINESS.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            z = {k: r.get(k) for k in fields}
            z.update(
                B_tokens_approx=r['B']['input_tokens_o200k_approx'],
                C_tokens_approx=r['C']['input_tokens_o200k_approx'],
                B_status=r['B']['status'],
                C_status=r['C']['status'],
            )
            w.writerow(z)
    for arm in ['B', 'C']:
        shutil.copyfile(
            O / 'requests' / f"{selected[0]['case_id']}_{arm}.json",
            O / 'examples' / f'EXAMPLE_{arm}.json',
        )
    parity = {
        'same_six_metrics': [
            'Material Evidence Error',
            'Unsupported Suspicion',
            'Unjustified Evidence Exclusion',
            'Valid Evidence Retention',
            'Counter-Evidence Handling',
            'Investigation Action Quality',
        ],
        'same_general_research_question': 'Do verified process facts improve accuracy, evidence preservation, counter-evidence handling and investigation action over the same source ledger?',
        'same_materiality': 'M1 factual distortion; M2 requires error actually used in investigation reasoning, adoption/exclusion or next action',
        'same_blinding': 'individual review, hide condition name and other response, labels and ranking; freeze prior to pairing; presentation may reveal condition',
        'same_relevance': 'per-case valid retention uses only applicable materially relevant verified facts; relevance must be fixed from the common case evidence before looking at investigator responses',
        'cycle_adaptation': 'Fan-in Q5 concerns eligible full execution structural equality; Cycle evidence supports only (hop,focal position,owner equivalence) simple-path signature. Do not call them the same or infer criminal recurrence. Questions about physical TX, roles, time, scope, ownership, alternatives and next action apply consistently.',
        'exact_investigator_prompt_is_fanin': 'NO: preserve previously frozen Cycle-adapted common B/C questions and original packets as requested; the six semantic evaluation constructs match, but typology-specific factual questions and evidence-opportunity counts are not literally identical.',
        'retention_material_relevance_status': 'PENDING_LEDGER_ONLY_MATERIALITY_REVIEW_BEFORE_GENERATION; raw factual opportunity applicability is precomputed but not itself a material-relevance determination',
        'blind_semantic_review_status': 'PENDING_AFTER_GENERATION',
        'source_fanin_contract': 'outputs/amlworld_rich_integrated_review_contract_v4/CONTRACT.json',
        'source_fanin_prompt': 'outputs/amlworld_rich_integrated_review_contract_v4/SYSTEM_PROMPT.txt',
    }
    dump(O / 'EVALUATION_PARITY.json', parity)
    stats = {
        'status': 'PACKETS_ASSEMBLED_PRE_GENERATION',
        'case_count': 28,
        'stratum_counts': dict(Counter(x['selection_group'] for x in selected)),
        'unique_strong_groups': len(set(x['strong_group'] for x in selected)),
        'reused_existing_cases': sum(x['reuses_previous_packet'] for x in selected),
        'new_cases': sum(not x['reuses_previous_packet'] for x in selected),
        'requests': 56,
        'all_requests_copied_without_modification': True,
        'common_factual_opportunities_by_type': dict(eligible),
        'typed_states': dict(states),
        'incomplete_search_cases': sum(r['incomplete_search'] for r in rows),
        'blocked_length_requests': sum(
            r[a]['status'] == 'BLOCKED_LENGTH' for r in rows for a in ['B', 'C']
        ),
        'max_B_tokens': max(r['B']['input_tokens_o200k_approx'] for r in rows),
        'max_C_tokens': max(r['C']['input_tokens_o200k_approx'] for r in rows),
        'sum_B_tokens': sum(r['B']['input_tokens_o200k_approx'] for r in rows),
        'sum_C_tokens': sum(r['C']['input_tokens_o200k_approx'] for r in rows),
        'tokenizer': 'local o200k_base estimate; actual provider usage and limits unverified',
        'prior_fanin_roster_overlaps': dict(prior),
        'other_exposure': 'NOT_VERIFIED exhaustively',
        'ledger_only_material_relevance': 'PENDING_BEFORE_GENERATION; human not required',
        'model_access_and_pricing': 'PENDING; no API calls made',
        'real_model_responses': 0,
        'labels_read': False,
        'training': False,
        'api_calls': 0,
    }
    dump(O / 'MANIFEST.json', stats)
    dump(
        O / 'SHA256.json',
        {
            str(p.relative_to(O)): sha(p)
            for p in sorted(O.rglob('*'))
            if p.is_file() and p.name != 'SHA256.json'
        },
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['--freeze']:
        freeze()
    elif sys.argv[1:] == ['--build']:
        build()
    else:
        raise SystemExit('use --freeze or --build')
