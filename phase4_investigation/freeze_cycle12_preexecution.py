#!/usr/bin/env python3
"""Freeze ledger-only Cycle case keys and cost preflight; never call an API."""
import hashlib, json, sys
from collections import defaultdict, Counter
from pathlib import Path
import tiktoken

R = Path(__file__).resolve().parents[1]
S = R / 'outputs/amlworld_cycle12_four_strata_investigation_v1'
O = R / 'outputs/amlworld_cycle12_four_strata_preexecution_v2'
F = R / 'outputs/amlworld_rich_integrated_review_contract_v4'


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_text())


def dump(p, x):
    p.write_text(
        json.dumps(x, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    )


def freeze():
    """Freeze the evidence policy before report generation."""
    assert not O.exists()
    assert read(S / 'VALIDATION.json')['status'] == 'PASS_OFFLINE_PACKET_INTEGRITY_NOT_LIVE_READY'
    d = {
        'status': 'LEDGER_ONLY_PREGEN_CASE_EVIDENCE_POLICY',
        'source_manifest_sha256': sha(S / 'SHA256.json'),
        'source_validation_sha256': sha(S / 'VALIDATION.json'),
        'fanin_evaluation_contract_sha256': sha(F / 'CONTRACT.json'),
        'fanin_review_schema_sha256': sha(F / 'REVIEW_SCHEMA.json'),
        'builder_sha256': sha(Path(__file__)),
        'purpose': 'case-level common observed facts, factual counterpoints and applicable retention opportunities frozen before responses; no AML label, pattern truth or model score',
        'materiality_policy': (
            'operational task-relative relevance: scope always; an observed ordered path; an '
            'observed focal role pair; an observed peer role pair; an observed peer comparable '
            'currency/amount pair; a documented owner comparison across at least two observed path'
            ' accounts, including distinct owners and shared owners; an observed distinct path '
            'structure when >1 or eligible repeated/nonrepeated comparison; an eligible disjoint '
            'variant comparison. Each family is one opportunity, any verified witness in that '
            'family can satisfy retention. Missing, incomplete, no opportunity or unknown owners '
            'are not absence. These task criteria are not expert validation, AML risk direction or'
            ' automatically true on every future response.'
        ),
        'counterpoints': 'Record incomplete search, missing comparison opportunity, missing ownership or incompatible currency where observed. Also list logically unavoidable limits separately: same funds, actual control and independent economic execution are not proven by ledger alone; no benign/AML conclusion follows.',
        'evaluation': 'same 6 qualitative Fan-in metrics; different Cycle-specific source facts, no false assertion that original FI Q1-Q6 were asked; M2 requires factual error used in actual reasoning, evidence adoption/rejection or action; assess relevant facts against same per-case key for both arms; freeze individual blind reviews before condition linking',
        'generator': 'gpt-5.2-2025-12-11, medium, default tier, max_output_tokens 8192, structured JSON, independent sessions, zero automatic retries',
        'reviewer': 'gpt-6.1-sol, high, default tier, max_output_tokens 16384, automated non-human reviewer; 56 independent single-response reviews, same per-case key, arm blind as far as format permits',
        'pilot_selection': (
            'two cases, min and max C input token count; both arms, 4 existing requests; select by'
            ' case ID for ties, no label or output. Both are included in 56, never regenerated. '
            'Gate transport/status/JSON/response mapping/truncation; TX/role/variant errors '
            'documented as research outcomes and do not alone justify prompt changes. Severe '
            'demonstrated input-format misdelivery or scope corruption stops without retry.'
        ),
        'cost_model': 'public standard uncached prices and locally estimated tokens; no cache discount assumed; actual billing and residual risk can differ. Hard spend cap must be explicitly configured and enforced before a paid request.',
        'no_labels': True,
        'no_api': True,
        'no_fitting': True,
    }
    O.mkdir(mode=0o700)
    dump(O / 'PREGEN_POLICY.json', d)
    dump(O / 'PREGEN_POLICY_SHA256.json', {'PREGEN_POLICY.json': sha(O / 'PREGEN_POLICY.json')})
    print('LEDGER POLICY FROZEN', flush=True)


def build():
    """Build the ledger-based evidence opportunities for each Cycle case."""
    assert not (O / 'MANIFEST.json').exists()
    d = read(O / 'PREGEN_POLICY.json')
    assert (
        sha(O / 'PREGEN_POLICY.json') == read(O / 'PREGEN_POLICY_SHA256.json')['PREGEN_POLICY.json']
    )
    assert (
        sha(S / 'SHA256.json') == d['source_manifest_sha256']
        and sha(S / 'VALIDATION.json') == d['source_validation_sha256']
        and sha(Path(__file__)) == d['builder_sha256']
    )
    for n, h in read(S / 'SHA256.json').items():
        assert sha(S / n) == h, n
    assert (
        sha(F / 'CONTRACT.json') == d['fanin_evaluation_contract_sha256']
        and sha(F / 'REVIEW_SCHEMA.json') == d['fanin_review_schema_sha256']
    )
    rr = read(S / 'READINESS.json')
    assert len(rr) == 28
    (O / 'case_keys').mkdir()
    enc = tiktoken.get_encoding('o200k_base')
    stats = Counter()
    review_ref_tokens = 0
    pilot = []
    for row in rr:
        case = row['case_id']
        x = read(S / 'review_reference' / f'{case}.json')
        common = x['common_source_facts']
        ev = x['independently_verified_observations']
        oldkey = x['ledger_fact_key_and_core_opportunities']
        ledger = {z['txid']: z for z in common['ledger_physical_transactions']}
        owners = common['documented_ownership']
        om = {z['account_id']: z['documented_entity_id'] for z in owners}
        focus = common['focal_account']
        scope = common['observation_scope']
        paths = ev['path_catalog_compact']['rows']
        pairs = ev['role_pairs_compact']['groups']
        vals = ev['feature_values']
        states = ev['feature_states']
        assert (
            focus == row['account_id']
            and len(vals) == 12
            and scope == oldkey['scope']
            and vals == oldkey['derived_12_factual_values']
        )
        assert all(t in ledger for seq, _ in paths for t in seq)
        key = {
            'case_id': case,
            'ledger_sha256': oldkey['common_ledger_sha256'],
            'source_reference_sha256': sha(S / 'review_reference' / f'{case}.json'),
            'scope': scope,
            'frozen_12_values': vals,
            'typed_states': states,
            'facts': {},
            'counterpoints': [],
            'limits': [
                'Strict chronology, amounts and currencies do not prove same funds.',
                'Documented ownership does not establish actual control.',
                'Equal path variants and disjoint time windows do not prove independent economic activity or criminal repetition.',
            ],
            'retention_opportunities': [],
        }

        def add(name, applicable, reason, witness):
            key['retention_opportunities'].append(
                {
                    'id': name,
                    'applicable': bool(applicable),
                    'task_material_rule': reason,
                    'witness': witness if applicable else None,
                    'denominator': 'one applicable case-family opportunity; do not multiply repeated anchor references; same for B and C',
                }
            )
            stats[name + '_applicable'] += int(bool(applicable))

        add(
            'SCOPE',
            True,
            'Scope and incompleteness delimit any supported claim.',
            {
                'scope_id': scope['scope_id'],
                'original_search_complete': scope['original_path_search_complete'],
                'retained_union_enumeration_complete': scope['retained_union_enumeration_complete'],
            },
        )
        candidates = sorted(paths, key=lambda z: (len(z[0]), tuple(z[0])))
        first = candidates[0] if candidates else None
        if first:
            seq, vid = first
            key['facts']['representative_ordered_path'] = {
                'txids': seq,
                'transactions': [ledger[t] for t in seq],
                'variant_signature': None if vid is None else ev['path_variant_dictionary'][vid],
            }
        add(
            'ORDERED_PATH',
            bool(first),
            'An observed chronological closed path directly answers the case investigation.',
            (
                {
                    'example_txids': first[0],
                    'alternatives': 'any independently verified saved path in the common reference',
                }
                if first
                else None
            ),
        )
        for group, family in [
            ('focal_SR', 'FOCAL_ROLE'),
            ('focal_RS', 'FOCAL_ROLE'),
            ('peer_RS', 'PEER_ROLE'),
        ]:
            if group == 'focal_RS' and (pairs['focal_SR'] or not pairs['focal_RS']):
                continue
            rows = pairs[group]
            example = sorted(rows, key=lambda z: (z[1], z[2], z[0]))[0] if rows else None
            if group == 'focal_SR' and not rows and pairs['focal_RS']:
                continue
            info = (
                None
                if example is None
                else {
                    'account_id': owners[example[0]]['account_id'],
                    'first_txid': example[1],
                    'second_txid': example[2],
                    'roles': group.split('_')[1],
                    'gap_minutes': example[3],
                    'all_deduplicated_pairs_in_reference': len(rows),
                    'alternatives': 'any valid pair of this family',
                }
            )
            key['facts'][family.lower()] = info
            add(
                family,
                bool(rows),
                'Observed object role transition is directly relevant to path reconstruction.',
                info,
            )
        comps = [z for z in pairs['peer_RS'] if z[4] is True]
        ex = sorted(comps, key=lambda z: (z[1], z[2], z[0]))[0] if comps else None
        info = (
            None
            if ex is None
            else {
                'account_id': owners[ex[0]]['account_id'],
                'received_txid': ex[1],
                'paid_txid': ex[2],
                'amount_minmax_ratio': ex[5],
                'eligible_pairs': len(comps),
                'all_peer_pairs': len(pairs['peer_RS']),
                'alternatives': 'any verified comparable pair',
            }
        )
        key['facts']['currency_amount'] = info
        add(
            'CURRENCY_AMOUNT',
            bool(comps),
            'Currency/amount comparability constrains flow interpretations without proving funds.',
            info,
        )
        pathactors = {ledger[t]['sender_account'] for seq, _ in paths for t in seq}
        entities = defaultdict(list)
        for a in sorted(pathactors):
            if om.get(a):
                entities[om[a]].append(a)
        shared = [
            {'documented_entity': e, 'accounts': v}
            for e, v in sorted(entities.items())
            if len(v) >= 2
        ]
        known = [
            {'account_id': a, 'documented_entity': om[a]} for a in sorted(pathactors) if om.get(a)
        ]
        ownerinfo = {
            'known_documented_owner_mappings': known,
            'shared_documented_owner_groups': shared,
            'unknown_owner_accounts': sorted(a for a in pathactors if not om.get(a)),
        }
        key['facts']['documented_owner_comparison'] = ownerinfo
        add(
            'DOCUMENTED_OWNER',
            len(known) >= 2,
            'Comparison of at least two documented path-account owners qualifies participant-independence claims; mapping is not proof of actual control.',
            ownerinfo,
        )
        variant_relevant = bool(paths) and (
            len(ev['path_variant_dictionary']) > 1
            or vals['cyx_same_variant_disjoint_windows'] is not None
        )
        add(
            'STRUCTURAL_VARIANT',
            variant_relevant,
            'Path signatures are meaningful here if at least two variants or an eligible repeat comparison exist.',
            (
                {
                    'variant_dictionary': ev['path_variant_dictionary'],
                    'source_catalog_sha256': sha(S / 'review_reference' / f'{case}.json'),
                }
                if variant_relevant
                else None
            ),
        )
        rep = vals['cyx_same_variant_disjoint_windows']
        repinfo = (
            {
                'result': rep,
                'state': states['cyx_same_variant_disjoint_windows'],
                'witnesses': ev['repeat_variant_disjoint_window_witnesses'],
                'scope_id': scope['scope_id'],
            }
            if rep is not None
            else None
        )
        key['facts']['variant_repeat_comparison'] = repinfo
        add(
            'VARIANT_REPETITION',
            rep is not None,
            'A completed eligible disjoint comparison supports a bounded match or bounded no-match.',
            repinfo,
        )
        if not vals['cyx_search_complete']:
            key['counterpoints'].append(
                {
                    'type': 'INCOMPLETE_SEARCH',
                    'description': 'Path search is incomplete; unobserved paths and repetition are UNKNOWN, not zero.',
                    'scope_id': scope['scope_id'],
                }
            )
        if rep is None:
            key['counterpoints'].append(
                {
                    'type': 'VARIANT_NOT_ESTABLISHED',
                    'description': 'No eligible complete comparison or incomplete search; absence cannot be concluded.',
                    'state': states['cyx_same_variant_disjoint_windows'],
                    'scope_id': scope['scope_id'],
                }
            )
        if rep == 0:
            key['counterpoints'].append(
                {
                    'type': 'NO_MATCH_IN_DECLARED_SCOPE',
                    'description': 'No matching path variant among eligible retained windows; does not prove global non-recurrence.',
                    'scope_id': scope['scope_id'],
                }
            )
        if not comps and pairs['peer_RS']:
            key['counterpoints'].append(
                {
                    'type': 'NO_COMPARABLE_PEER_AMOUNT',
                    'description': 'No peer role pair is eligible for the declared same-currency positive-amount ratio.',
                    'scope_id': scope['scope_id'],
                }
            )
        if any(not om.get(a) for a in pathactors):
            key['counterpoints'].append(
                {
                    'type': 'OWNER_UNKNOWN',
                    'description': 'At least one path account lacks documented ownership; missing is not an independent owner.',
                    'scope_id': scope['scope_id'],
                }
            )
        assert len({a['id'] for a in key['retention_opportunities']}) == len(
            key['retention_opportunities']
        )
        dump(O / 'case_keys' / f'{case}.json', key)
        review_ref_tokens += (
            len(enc.encode((S / 'review_reference' / f'{case}.json').read_text())) * 2
        )
    ordered = sorted(rr, key=lambda x: (x['C']['input_tokens_o200k_approx'], x['case_id']))
    pilot = [
        ordered[0]['case_id'],
        sorted(rr, key=lambda x: (-x['C']['input_tokens_o200k_approx'], x['case_id']))[0][
            'case_id'
        ],
    ]
    assert len(set(pilot)) == 2
    dump(
        O / 'PILOT_ORDER.json',
        {
            'cases': pilot,
            'arms_each': ['B', 'C'],
            'calls': 4,
            'included_in_total_56': True,
            'no_retry': True,
            'basis': 'minimum and maximum C estimated token length; stable case-ID tiebreak',
            'performance_is_not_a_reselection_rule': True,
        },
    )
    gen_tokens = sum(
        z['B']['input_tokens_o200k_approx'] + z['C']['input_tokens_o200k_approx'] for z in rr
    )
    sys_tokens = len(enc.encode((F / 'SYSTEM_PROMPT.txt').read_text()))
    schema_tokens = len(enc.encode((F / 'REVIEW_SCHEMA.json').read_text()))
    static_review = 56 * (sys_tokens + schema_tokens + 512)
    gen_guard = 56 * 512
    # Input budgeting includes explicit estimated output-as-review-input assumption; it is not an invoice.
    gen = lambda n: (gen_tokens + gen_guard) * 1.75 / 1e6 + 56 * n * 14 / 1e6
    rev = (
        lambda genout, revout: (review_ref_tokens + 56 * genout + static_review) * 2 / 1e6
        + 56 * revout * 10 / 1e6
    )
    costs = {
        'pricing_as_of_utc_date': '2026-11-16',
        'generator_public_model': 'gpt-5.2-2025-12-11',
        'generator_input_usd_per_million': 1.75,
        'generator_output_usd_per_million': 14,
        'generator_output_max': 8192,
        'review_model': 'gpt-6.1-sol',
        'review_input_usd_per_million': 2,
        'review_output_usd_per_million': 10,
        'review_output_max': 16384,
        'generation_input_estimate': gen_tokens,
        'generation_safety_input_tokens': gen_guard,
        'review_reference_input_estimate': review_ref_tokens,
        'review_fixed_schema_instruction_and_guard_estimate': static_review,
        'typical_generator_output_tokens_each': 3000,
        'typical_reviewer_output_tokens_each': 4000,
        'typical_generation_usd': round(gen(3000), 6),
        'typical_review_usd': round(rev(3000, 4000), 6),
        'typical_total_usd': round(gen(3000) + rev(3000, 4000), 6),
        'maximum_output_assumption_generation_usd': round(gen(8192), 6),
        'maximum_output_assumption_review_usd': round(rev(8192, 16384), 6),
        'maximum_output_assumption_total_usd': round(gen(8192) + rev(8192, 16384), 6),
        'approximation': 'tokenization and wrapper overhead estimated, no caching discount, standard public rates, excludes tax, regional surcharge and uncertain failed-request billing; not an account balance nor a strict billing guarantee',
        'budget_status': 'UNSET_USER_CAP_REQUIRED',
        'sources': [
            'https://developers.openai.com/api/docs/models/gpt-5.2',
            'https://developers.openai.com/api/docs/models/gpt-6.1-sol',
        ],
    }
    dump(O / 'COST_PREFLIGHT.json', costs)
    dump(O / 'MATERIAL_RELEVANCE_COUNTS.json', dict(stats))
    dump(
        O / 'MANIFEST.json',
        {
            'case_count': 28,
            'case_keys': 28,
            'question_source': 'six original qualitative metrics, Cycle-adapted factual questions',
            'pilot_calls': 4,
            'planned_generation': 56,
            'planned_review': 56,
            'opportunity_counts': dict(stats),
            'key_status': 'PRE_RESPONSE_TASK_RELATIVE_RULE_FIXED',
            'aml_labels_read': False,
            'api_generation_calls': 0,
            'review_calls': 0,
            'model_fits': 0,
            'budget_status': 'UNSET_USER_CAP_REQUIRED',
        },
    )
    dump(
        O / 'SHA256.json',
        {
            str(p.relative_to(O)): sha(p)
            for p in sorted(O.rglob('*'))
            if p.is_file() and p.name != 'SHA256.json'
        },
    )
    print(
        json.dumps(
            {'cases': len(rr), 'pilot': pilot, 'cost': costs, 'opportunities': dict(stats)},
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == '__main__':
    if sys.argv[1:] == ['--freeze']:
        freeze()
    elif sys.argv[1:] == ['--build']:
        build()
    else:
        raise SystemExit('use --freeze or --build')
