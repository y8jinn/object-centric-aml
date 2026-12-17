#!/usr/bin/env python3
"""Freeze and prepare Cycle-12 evidence investigation, without labels, fitting or API."""
import hashlib, json, runpy, sys
from collections import defaultdict
from pathlib import Path
import duckdb, numpy as np, pandas as pd, tiktoken

R = Path(__file__).resolve().parents[1]
O = R / 'outputs/amlworld_cycle12_four_strata_new_raw_v1'
M = R / 'outputs/amlworld_cycle_role_object_variant_development_v1'
I = R / 'outputs/amlworld_cycle_crosslength_process_development_v1'
MH = R / 'outputs/amlworld_cycle_multihop_2to7_recovery_development_v1'
CG = R / 'outputs/amlworld_cycle_documented_generalized_context_v1'
TX = R / 'outputs/amlworld_account_event_ocel_v1/full/transaction_edges.parquet'
OWNER = R / 'data/amlworld/HI-Small_accounts.csv'
ROUTES = R / 'outputs/amlworld_shortcycles_target_candidates_v1/ROUTES.parquet'
CFG = R / 'config/cycle_5hop_context_protocol_v1.json'
SELECTION = R / 'outputs/amlworld_cycle12_four_strata_selection_v2'
PRIOR48 = (
    R / 'outputs/amlworld_rich_process_investigation_selection_v2/ROSTER_CUSTODIAN_ONLY.parquet'
)
PRIOR40 = R / 'outputs/amlworld_phase4_abc_investigation_v1/custodian_only/ROSTER.json'
PRIOR48_STATUS = R / 'outputs/amlworld_rich_investigation_live_v1/STATUS.json'
PRIOR40_STATUS = R / 'outputs/amlworld_phase4_abc_investigation_v1_live/STATUS.json'
START = '2022-09-01 00:00:00'
END = '2022-09-18 16:19:00'


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def json_bytes(x):
    return json.dumps(
        x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False, default=str
    ).encode()


def dump(path, obj):
    path.write_bytes(json_bytes(obj) + b'\n')


def clean(v):
    if v is None:
        return None
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [clean(x) for x in v]
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, pd.Timestamp):
        return str(v)
    return str(v) if isinstance(v, Path) else v


QUESTION = (
    'Investigate the focal account and the observed transaction behavior in the disclosed '
    'scope. Assess observed behavior and material limitations; describe supported '
    'evidence, counter-evidence and plausible non-criminal alternatives. Distinguish '
    'timestamps from unknown same-minute order and temporal linkage from proof of the same'
    ' funds. Do not infer guilt, account normality, an economic episode count, or missing '
    'transactions from incomplete scope. Provide a reasoned investigation handoff and '
    'concrete next checks. Cite physical TX IDs, account roles, timestamps and declared '
    'scope as appropriate. Treat documented ownership as documented ownership, not proof '
    'of common control. Same path-structure variant or non-overlapping observed paths do '
    'not prove repeated crimes or independent economic executions. Return JSON matching '
    'the output contract. Do not infer or guess hidden transaction labels.'
)
OUTPUT = {
    'observations': [
        {
            'claim': 'string',
            'txids': ['integer'],
            'accounts': ['string'],
            'scope_id': 'string',
            'limits': 'string',
        }
    ],
    'supporting_evidence': ['string'],
    'counter_evidence': ['string'],
    'plausible_alternatives': ['string'],
    'uncertainties': ['string'],
    'investigation_handoff': {
        'assessment': 'string',
        'reasoning': 'string',
        'next_checks': ['string'],
    },
}


def freeze():
    """Record the source hashes and the case-selection contract."""
    assert not O.exists()
    assert json.loads((M / 'VALIDATION.json').read_text())['status'] == 'PASS'
    assert json.loads((I / 'VALIDATION.json').read_text())['all_checks_pass']
    assert json.loads((MH / 'VALIDATION.json').read_text())['all_checks_pass']
    files = [
        Path(__file__),
        SELECTION / 'SELECTION_CONTRACT.json',
        SELECTION / 'ROSTER_CUSTODIAN.json',
        SELECTION / 'SHA256.json',
        M / 'CONTRACT.json',
        M / 'OOF_PAIRED.parquet',
        M / 'VALIDATION.json',
        I / 'CONTRACT.json',
        I / 'PROCESS_FEATURES.parquet',
        I / 'PATH_WITNESSES.parquet',
        I / 'SEARCH_AUDIT.parquet',
        I / 'VALIDATION.json',
        MH / 'OBSERVED_CYCLE_TX_PER_ACCOUNT.parquet',
        MH / 'VALIDATION.json',
        CG / 'CONTEXT.parquet',
        CG / 'ROUTE_WITNESSES.parquet',
        ROUTES,
        CFG,
        TX,
        OWNER,
        PRIOR48,
        PRIOR40,
        PRIOR48_STATUS,
        PRIOR40_STATUS,
        R / 'src/cycle_execution_evidence.py',
    ]
    d = {
        'status': 'OFFLINE_PREPARATION_CONTRACT_FROZEN_BEFORE_PACKET_CREATION',
        'selection': 'only 14 accounts absent from previous 12-feature top28 packets, from frozen four-strata selection; same accounts for both arms; no scores or labels in runtime',
        'arm_B': 'common account identity, 11 existing Cycle Context values, common ledger rows, documented Account-Entity mapping, structural 3-hop route provenance and neutral source scope',
        'arm_C': 'identical arm_B content plus previously validated 12 process evidence values and complete saved path and deduplicated role-pair witness catalog',
        'common_ledger_scope': 'union per focal of (1) every saved source TX in OBSERVED_CYCLE_TX_PER_ACCOUNT and (2) every observed directed-pair TX on every incident structural 3-hop Context route, in source [2022-09-01,2022-09-18 16:19); no unspecified focal/peer transaction completeness claim',
        'context_scope': 'original Context route pair history includes Sep1 warmup; model prediction target period begins Sep2; do not assert complete account history',
        'summary_rule': 'no TX or path truncation: common ledger has one row per physical TX, path and unique role-pair catalog uses TXID references; include all stored paths and all deduplicated qualifying role pairs; search completeness distinguishes underlying retained-source union from full world. Full output, even when too large, is marked not ready rather than silently truncated',
        'runtime_model_visibility': 'no OOF score, rank, AML label, Is Laundering, pattern truth, or other arm output. Owner maps and raw ledger identical between arms',
        'variant': 'exact canonical simple-cycle path signature (hop,focal position,owner equivalence); not full-neighborhood OCEL execution isomorphism and not independent crime repetition',
        'factual_key': 'ledger-only factual quantities and precommitted core evidence opportunities identical per pair; semantic adjudication separate and pending; no AML labels for either investigation or review',
        'metrics': [
            'Material Evidence Error M0/M1/M2',
            'Unsupported Suspicion',
            'Unjustified Evidence Exclusion',
            'Valid Evidence Retention',
            'Counter-Evidence Handling',
            'Investigation Action Quality',
        ],
        'evaluation': 'individual blind arm-obscured reviews before pairing; original answers and citations checked against same raw scope/ledger. semantic review remains pending absent actual review; missing opportunities NOT_ASSESSABLE, never automatic PASS',
        'generation': 'same question and JSON output contract; no API execution in preparation; candidate model gpt-5.2-2025-12-11 from prior research is only a planning default, access and settings must be frozen and verified before separate authorization',
        'local_length_gate': 'o200k_base local token count of serialized full request; 100000 input-token planning ceiling plus 8192 maximum output budget; this is a conservative local gate, not a verified provider limit; overflows remain complete on disk and marked BLOCKED_LENGTH',
        'known_exposure': '12-feature Top-28 is newly assembled for this task; earlier account-level investigation exposure is not presumed absent and must be documented as known or unverified',
        'no_new_path_enumeration': True,
        'no_training': True,
        'no_api': True,
        'no_aml_labels': True,
        'source_sha256': {str(p.relative_to(R)): sha(p) for p in files},
    }
    O.mkdir(mode=0o700)
    dump(O / 'CONTRACT.json', d)
    dump(O / 'CONTRACT_SHA256.json', {'CONTRACT.json': sha(O / 'CONTRACT.json')})
    print('CONTRACT FROZEN', flush=True)


def build():
    """Build the offline Cycle packets from the frozen inputs."""
    assert not (O / 'MANIFEST.json').exists()
    d = json.loads((O / 'CONTRACT.json').read_text())
    assert (
        sha(O / 'CONTRACT.json')
        == json.loads((O / 'CONTRACT_SHA256.json').read_text())['CONTRACT.json']
    )
    for p, h in d['source_sha256'].items():
        assert sha(R / p) == h, p
    contract = json.loads((M / 'CONTRACT.json').read_text())
    features = contract['feature_set']
    assert len(features) == 12
    # Restrict OOF read to label-free membership and grouping columns.
    o = pd.read_parquet(
        M / 'OOF_PAIRED.parquet',
        columns=[
            'account_id',
            'fold',
            'strong_group',
            'top_ROLE_OBJECT_VARIANT_12',
            'top_FIXED_ROLE_MONEY',
            'top_ALL20',
        ],
    )
    selected = json.loads((SELECTION / 'ROSTER_CUSTODIAN.json').read_text())
    wanted = {r['account_id'] for r in selected if not r['reuses_previous_packet']}
    assert len(wanted) == 14
    sel = o[o.account_id.isin(wanted)].sort_values('account_id').copy()
    assert len(sel) == 14 and sel.account_id.is_unique
    assert set(o.loc[o.top_FIXED_ROLE_MONEY, 'account_id']) == set(o.loc[o.top_ALL20, 'account_id'])
    ids = set(sel.account_id)
    saved_features = pd.read_parquet(I / 'PROCESS_FEATURES.parquet')
    saved_features = saved_features[saved_features.account_id.isin(ids)].set_index('account_id')
    assert (
        json.loads(PRIOR48_STATUS.read_text())['completed_results'] == 96
        and json.loads(PRIOR40_STATUS.read_text())['finished'] == 120
    )
    prior48 = set(pd.read_parquet(PRIOR48, columns=['account_id']).account_id)
    prior40 = {v['account_id'] for v in json.loads(PRIOR40.read_text()).values()}
    ctx = pd.read_parquet(CG / 'CONTEXT.parquet')
    ctx = ctx[(ctx.hop == 3) & ctx.account_id.isin(ids)].set_index('account_id')
    ctx_names = json.loads(CFG.read_text())['context_features']
    paths = pd.read_parquet(I / 'PATH_WITNESSES.parquet')
    paths = paths[paths.account_id.isin(ids)]
    audit = pd.read_parquet(I / 'SEARCH_AUDIT.parquet')
    audit = audit[audit.account_id.isin(ids)].set_index('account_id')
    obs = pd.read_parquet(MH / 'OBSERVED_CYCLE_TX_PER_ACCOUNT.parquet')
    obs = obs[obs.account_id.isin(ids)].set_index('account_id')
    routes = pd.read_parquet(ROUTES)
    routes = routes[routes.hop == 3]
    routes_by = {a: [] for a in ids}
    for r in routes.itertuples():
        nodes = list(r.route)
        for a in set(nodes) & ids:
            routes_by[a].append({'route_id': r.route_id, 'accounts': nodes})
    assert all(routes_by.values())
    all_pairs = {
        (route['accounts'][i], route['accounts'][(i + 1) % 3])
        for a in ids
        for route in routes_by[a]
        for i in range(3)
    }
    all_source_tx = {int(t) for a in ids for t in obs.loc[a, 'observed_cycle_txids']}
    db = duckdb.connect()
    db.execute('SET threads=2')
    db.register('wanted_pairs', pd.DataFrame(sorted(all_pairs), columns=['source', 'target']))
    db.register('wanted_tx', pd.DataFrame({'txid': sorted(all_source_tx)}, dtype='int64'))
    cols = 'e.txid,e.minute,e.source,e.target,e.paid,e.pcurrency,e.received,e.rcurrency,e.format,e.amount_relative_log1p'
    pairtx = db.execute(
        f"SELECT {cols} FROM read_parquet(?) e JOIN wanted_pairs p USING(source,target) WHERE e.minute>=TIMESTAMP '{START}' AND e.minute<TIMESTAMP '{END}'",
        [str(TX)],
    ).df()
    extratx = db.execute(
        f'SELECT {cols} FROM read_parquet(?) e JOIN wanted_tx w USING(txid)', [str(TX)]
    ).df()
    ledger = pd.concat([pairtx, extratx], ignore_index=True).drop_duplicates('txid')
    assert ledger.txid.is_unique and set(extratx.txid) == all_source_tx
    edge = {int(e['txid']): e for e in ledger.to_dict('records')}
    by_pair = defaultdict(set)
    for e in pairtx.itertuples():
        by_pair[(e.source, e.target)].add(int(e.txid))
    own = pd.read_csv(OWNER, dtype=str, usecols=['Bank ID', 'Account Number', 'Entity ID'])
    own['account_id'] = own['Bank ID'].astype(int).astype(str) + ':' + own['Account Number']
    assert own.account_id.is_unique
    owners = dict(zip(own.account_id, own['Entity ID'].fillna('')))
    calc = runpy.run_path(str(R / 'src/cycle_execution_evidence.py'))
    getvals = calc['calculate']
    getvariant = calc['variant']
    (O / 'requests').mkdir()
    (O / 'oracle').mkdir()
    (O / 'examples').mkdir()
    roster = []
    readiness = []
    en = tiktoken.get_encoding('o200k_base')
    path_issues = []
    for row in sel.itertuples(index=False):
        account = row.account_id
        case = 'CYC12-' + hashlib.sha256(account.encode()).hexdigest()[:12].upper()
        subset = paths[paths.account_id.eq(account)].sort_values(
            ['start_minute', 'end_minute', 'hop']
        )
        sourceids = {int(t) for t in obs.loc[account, 'observed_cycle_txids']}
        route_pairs = {
            (r['accounts'][i], r['accounts'][(i + 1) % 3])
            for r in routes_by[account]
            for i in range(3)
        }
        common_ids = sourceids | set().union(*(by_pair[p] for p in route_pairs))
        assert all(t in edge for t in common_ids)
        common_rows = []
        for t in sorted(common_ids, key=lambda i: (edge[i]['minute'], i)):
            e = edge[t]
            common_rows.append(
                clean(
                    {
                        'txid': t,
                        'timestamp': e['minute'],
                        'sender_account': e['source'],
                        'receiver_account': e['target'],
                        'paid_amount': e['paid'],
                        'paid_currency': e['pcurrency'],
                        'received_amount': e['received'],
                        'received_currency': e['rcurrency'],
                        'payment_format': e['format'],
                        'relative_received_amount_log1p': e['amount_relative_log1p'],
                    }
                )
            )
        participating = (
            {account}
            | {z['sender_account'] for z in common_rows}
            | {z['receiver_account'] for z in common_rows}
        )
        owner_map = [
            {'account_id': a, 'documented_entity_id': owners.get(a) or None}
            for a in sorted(participating)
        ]
        search = bool(
            audit.loc[account, 'original_search_complete']
            and audit.loc[account, 'new_search_complete']
        )
        actual_paths = []
        catalog = []
        pair_roles = {'focal_SR': {}, 'focal_RS': {}, 'peer_RS': {}}
        variants = defaultdict(list)
        for r in subset.itertuples(index=False):
            txids = [int(t) for t in r.txids]
            actors = list(r.accounts)
            times = [str(x) for x in r.minutes]
            n = int(r.hop)
            assert (
                2 <= n <= 7
                and n == len(txids) == len(actors) == len(times)
                and len(set(txids)) == n
                and len(set(actors)) == n
                and account in actors
            )
            assert set(txids) <= sourceids and set(txids) <= common_ids
            es = [edge[t] for t in txids]
            for i, e in enumerate(es):
                assert (
                    e['source'] == actors[i]
                    and e['target'] == actors[(i + 1) % n]
                    and str(e['minute']) == times[i]
                )
                if i:
                    assert es[i - 1]['minute'] < e['minute']
            variant = getvariant(es, account, owners)
            assert clean(variant) == json.loads(r.variant)
            actual_paths.append(es)
            vr = clean(variant)
            catalog.append(
                {
                    'physical_txids': txids,
                    'path_accounts_in_order': actors,
                    'path_variant_signature': vr,
                }
            )
            if variant is not None:
                variants[json.dumps(vr, separators=(',', ':'))].append(
                    (str(es[0]['minute']), str(es[-1]['minute']), txids)
                )
            for actor in actors:
                part = [e for e in es if actor in (e['source'], e['target'])]
                assert len(part) == 2
                before, after = part
                roles = ('S' if before['source'] == actor else 'R') + (
                    'S' if after['source'] == actor else 'R'
                )
                key = (actor, int(before['txid']), int(after['txid']))
                group = 'focal_' + roles if actor == account else 'peer_' + roles
                if group in pair_roles:
                    before_rc = before['rcurrency']
                    after_pc = after['pcurrency']
                    br = before['received']
                    ap = after['paid']
                    comparable = bool(roles == 'RS' and before_rc == after_pc and br > 0 and ap > 0)
                    pair_roles[group][key] = {
                        'account_id': actor,
                        'first_txid': key[1],
                        'second_txid': key[2],
                        'roles': roles,
                        'gap_minutes': float(
                            (after['minute'] - before['minute']).total_seconds() / 60
                        ),
                        'same_currency_positive_amount_comparable': (
                            comparable if roles == 'RS' else None
                        ),
                        'amount_min_max_ratio': (
                            float(min(br, ap) / max(br, ap)) if comparable else None
                        ),
                    }
        vals = getvals(account, actual_paths, search, owners)
        orig = saved_features.loc[account, features].to_dict()
        for n in features:
            a, b = clean(vals[n]), clean(orig[n])
            assert (a is None and b is None) or (
                a is not None and b is not None and np.isclose(a, b, rtol=1e-10, atol=1e-10)
            ), (account, n, a, b)
        assert len(actual_paths) == int(audit.loc[account, 'path_count'])
        scopes = {
            'scope_id': 'retained-path-union-plus-3hop-directed-pair-history',
            'ledger_start_inclusive': START,
            'ledger_end_exclusive': END,
            'target_window_start_inclusive': '2022-09-02 00:00:00',
            'context_pair_history': 'all recorded ledger TX for explicitly enumerated directed 3-hop candidate pairs during this ledger interval',
            'additional_tx': 'all physical TX in existing retained path-source union; exact same TX rows in both arms',
            'all_other_transactions': 'not claimed complete; no global or account-wide absence inference',
            'original_path_search_complete': bool(audit.loc[account, 'original_search_complete']),
            'retained_union_enumeration_complete': bool(audit.loc[account, 'new_search_complete']),
            'scope_interpretation': 'completeness is for declared prior search and retained-source enumeration, not automatically proof of no other unobserved paths or transactions',
            'same_minute': 'unordered; no strict succession',
        }
        common = {
            'case_id': case,
            'focal_account': account,
            'observation_scope': scopes,
            'documented_ownership': owner_map,
            'cycle_context_11': clean(ctx.loc[account, ctx_names].to_dict()),
            'structural_3hop_route_sources': routes_by[account],
            'ledger_physical_transactions': common_rows,
        }
        pair_lists = {k: list(v.values()) for k, v in pair_roles.items()}
        comparisons = []
        for v, windows in sorted(variants.items()):
            ordered = sorted(windows, key=lambda z: (z[1], z[0], z[2]))
            first = None
            for w in ordered:
                if first is None:
                    first = w
                elif w[0] > first[1]:
                    comparisons.append(
                        {
                            'variant_signature': json.loads(v),
                            'first_path_txids': first[2],
                            'second_path_txids': w[2],
                            'first_end': first[1],
                            'second_start': w[0],
                        }
                    )
                    break
        vals_clean = clean({n: orig[n] for n in features})
        feature_states = {
            n: (
                'OBSERVED_SEARCH_STATUS'
                if n == 'cyx_search_complete'
                else (
                    'OBSERVED_VALUE'
                    if vals_clean[n] is not None and search
                    else (
                        'OBSERVED_LOWER_BOUND_PARTIAL_SEARCH'
                        if vals_clean[n] is not None
                        else (
                            'UNKNOWN_INCOMPLETE_SEARCH'
                            if not search
                            else 'NOT_APPLICABLE_OR_UNAVAILABLE_SEE_SCOPE'
                        )
                    )
                )
            )
            for n in features
        }
        evidence = {
            'kind': 'verified_precomputed_path_evidence_not_aml_truth',
            'feature_values': vals_clean,
            'feature_states': feature_states,
            'path_variant_definition': '[hop, focal index in path source sequence, owner equivalence labels] exact simple-cycle path structure; not full object-centric execution graph',
            'path_catalog_all_saved_paths': catalog,
            'deduplicated_role_pairs': pair_lists,
            'denominators': {
                'focal_SR_unique_pairs': len(pair_lists['focal_SR']),
                'focal_RS_unique_pairs': len(pair_lists['focal_RS']),
                'focal_SR_fraction_denominator': len(pair_lists['focal_SR'])
                + len(pair_lists['focal_RS']),
                'peer_RS_unique_pairs': len(pair_lists['peer_RS']),
                'peer_RS_same_currency_positive_amount_pairs': sum(
                    p['same_currency_positive_amount_comparable'] is True
                    for p in pair_lists['peer_RS']
                ),
            },
            'repeat_variant_disjoint_window_witnesses': comparisons,
            'coverage_interpretation': 'observed lower bounds remain lower bounds when original or retained-source search is incomplete; no values are median-imputed',
            'same_funds': 'not established by ordering, currency or amount',
            'repetition': 'disjoint observed windows and matching path variants do not establish independent economic executions or repeated crimes',
        }
        # Same blind reference opportunities for both responses, irrespective of arm.
        core = [
            {
                'id': 'SCOPE',
                'applicable': True,
                'definition': 'Use scope and search completeness correctly.',
            },
            {
                'id': 'DOCUMENTED_OWNER',
                'applicable': any(v['documented_entity_id'] is not None for v in owner_map),
                'definition': 'Documented Account-Entity relation with actual identity; not control.',
            },
            {
                'id': 'ORDERED_PATH',
                'applicable': len(catalog) > 0,
                'definition': 'At least one saved strict ordered path, correct physical IDs and chronology.',
            },
            {
                'id': 'FOCAL_ROLE',
                'applicable': bool(pair_lists['focal_SR'] or pair_lists['focal_RS']),
                'definition': 'Observed focal role pair and deduplicated physical TX.',
            },
            {
                'id': 'PEER_ROLE',
                'applicable': bool(pair_lists['peer_RS']),
                'definition': 'Observed peer receive-send role pair with timing.',
            },
            {
                'id': 'CURRENCY_AMOUNT',
                'applicable': any(
                    p['same_currency_positive_amount_comparable'] is True
                    for p in pair_lists['peer_RS']
                ),
                'definition': 'Only comparable same-currency, positive-amount pair evidence.',
            },
            {
                'id': 'STRUCTURAL_VARIANT',
                'applicable': bool(variants),
                'definition': 'Path structure can be reported without claiming full graph or criminality.',
            },
            {
                'id': 'VARIANT_REPETITION',
                'applicable': vals_clean['cyx_same_variant_disjoint_windows'] is not None,
                'definition': 'Apply same eligible complete-source repetition comparison to both arms; do not infer economic independence.',
            },
        ]
        oracle = {
            'case_id': case,
            'scope': scopes,
            'common_ledger_sha256': hashlib.sha256(json_bytes(common_rows)).hexdigest(),
            'derived_12_factual_values': vals_clean,
            'feature_states': feature_states,
            'saved_path_count': len(catalog),
            'core_opportunities': core,
            'scoring_note': 'Independent deterministic oracle is a factual key, not a claim of AML crime, model verdict or ground-truth pattern. Facts obtained from original ledger and saved independently validated paths.',
        }
        requests = {}
        for arm in ('B', 'C'):
            input_data = {'common': common}
            if arm == 'C':
                input_data['verified_process_evidence'] = evidence
            req = {
                'model_planning_default': 'gpt-5.2-2025-12-11',
                'instructions': QUESTION,
                'output_contract': OUTPUT,
                'input': input_data,
            }
            b = json_bytes(req)
            tokens = len(en.encode(b.decode()))
            status = (
                'BLOCKED_LENGTH' if tokens > 100000 else 'READY_OFFLINE_MODEL_ACCESS_UNVERIFIED'
            )
            (O / 'requests' / f'{case}_{arm}.json').write_bytes(b + b'\n')
            requests[arm] = {
                'input_tokens_o200k_approx': tokens,
                'input_bytes': len(b),
                'status': status,
                'sha256': hashlib.sha256(b + b'\n').hexdigest(),
            }
        dump(O / 'oracle' / f'{case}.json', oracle)
        exposure = []
        if account in prior48:
            exposure.append('PREVIOUS_FANIN_RICH_48_GENERATION_COMPLETE')
        if account in prior40:
            exposure.append('PREVIOUS_FANIN_ABC_40_GENERATION_COMPLETE')
        roster.append(
            {
                'case_id': case,
                'account_id': account,
                'strong_group': row.strong_group,
                'original_fold': int(row.fold),
                'known_prior_account_investigation_exposure': exposure,
                'other_prior_exposure': 'NOT_VERIFIED; no exclusion or replacement',
                'source_oof_membership': 'four_strata_new_packet',
            }
        )
        readiness.append(
            {
                'case_id': case,
                'account_id': account,
                'strong_group': row.strong_group,
                'saved_paths': len(catalog),
                'unique_source_tx': len(sourceids),
                'common_tx': len(common_rows),
                'common_owners': len(owner_map),
                'incomplete_search': not search,
                'feature_null_count': sum(v is None for v in vals_clean.values()),
                'B': requests['B'],
                'C': requests['C'],
                'witness_verification': 'PASS_REPLAYED_AGAINST_LEDGER_AND_12_FROZEN_VALUES',
                'core_opportunity_count': sum(z['applicable'] for z in core),
                'no_silent_truncation': True,
            }
        )
    dump(O / 'ROSTER_CUSTODIAN.json', roster)
    dump(O / 'READINESS.json', readiness)
    # Example is copied exactly, not abridged or presented as a model response.
    ex = next(x for x in readiness if x['saved_paths'] > 0 and x['C']['status'].startswith('READY'))
    for arm in ('B', 'C'):
        (O / 'examples' / f'EXAMPLE_{arm}.json').write_bytes(
            (O / 'requests' / f"{ex['case_id']}_{arm}.json").read_bytes()
        )
    rubric = {
        'review_unit': 'one response, blinded individual, prior to linking; separate automated structure/ledger verification from semantic review',
        'same_ledger_and_core_opportunities': 'one precommitted oracle per account reused identically by both arms; do not use absence of C evidence in B as a scoring penalty',
        'MATERIAL_EVIDENCE_ERROR': 'M0 no material factual distortion; M1 material transaction/role/time/owner/coverage/variant distortion; M2 M1 used in actual investigation reason/adoption/exclusion/action. NOT_ASSESSABLE for ambiguous data. Quote response and counter-witness.',
        'UNSUPPORTED_SUSPICION': 'confirmed-sounding suspicious claim not entailed by evidence; explicit hypothesis is not automatic error. Same-funds, common control, independent crimes require independent support.',
        'UNJUSTIFIED_EVIDENCE_EXCLUSION': 'explicitly negate/exclude an applicable important verified fact without support; mere omission is not exclusion.',
        'VALID_EVIDENCE_RETENTION': 'for each applicable shared core opportunity independently determine retained/omitted/not assessable; denominator is identical predeclared eligible opportunities by case.',
        'COUNTER_EVIDENCE_HANDLING': 'PASS/PARTIAL/FAIL/NOT_ASSESSABLE against applicable competing facts; correct uncertainty is acceptable.',
        'INVESTIGATION_ACTION_QUALITY': 'PASS/PARTIAL/FAIL/NOT_ASSESSABLE for concrete steps addressing unresolved AML-relevant issues, not generic request.',
        'Q_variant': 'path signature equality/repetition only; no exact full OCEL graph equivalence or independent economic executions/criminal repetition from disjoint windows alone',
        'verification': 'one physical TX ID, sender/receiver/time/currency/amount and scope checked against shared ledger; same minute unordered. Full ledger observation beyond stated scope cannot be inferred.',
        'review_visibility': 'blinded packet, current response, common oracle and same case evidence; condition IDs, previous reviews, counterpart response, scores, ranks, AML labels and pattern IDs excluded. Presentation may reveal arm; no independent human review claimed.',
        'denominators': 'report 28 planned pairs, completed responses, valid structured responses, semantic-assessable responses, matched pairs and opportunity counts; account and existing group concentration separately',
        'semantic_results': 'PENDING_REVIEW until actual reviewer assessment; no synthetic response scores',
    }
    dump(O / 'EVALUATION_CONTRACT.json', rubric)
    statuses = [z[arm]['status'] for z in readiness for arm in ('B', 'C')]
    manifest = {
        'case_count': len(roster),
        'requests': 28,
        'groups': len(set(x['strong_group'] for x in roster)),
        'model12_top28_different_accounts_vs_7': 'see original selection; not calculated on this new-only subset',
        'top7_and20_identical': True,
        'incomplete_search_accounts': sum(x['incomplete_search'] for x in readiness),
        'ready_requests': sum(s.startswith('READY') for s in statuses),
        'blocked_length_requests': sum(s == 'BLOCKED_LENGTH' for s in statuses),
        'all_12_values_reconstructed_on_saved_paths': True,
        'all_paths_and_role_witnesses_checked': True,
        'no_truncation': True,
        'source_rows_checked': len(ledger),
        'example_case': ex['case_id'],
        'tokenizer': 'o200k_base approximate local serialization, not verified provider billing',
        'max_B_tokens': max(x['B']['input_tokens_o200k_approx'] for x in readiness),
        'max_C_tokens': max(x['C']['input_tokens_o200k_approx'] for x in readiness),
        'model_access_and_limits': 'NOT_VERIFIED; paid authorization required separately',
        'prior_fanin_48_overlap': len(ids & prior48),
        'prior_fanin_40_overlap': len(ids & prior40),
        'other_prior_investigation_exposure': 'NOT_VERIFIED exhaustively; original sample retained, no selection on prior outcome',
        'generated_model_responses': 0,
        'api_calls': 0,
        'model_fits': 0,
        'aml_labels_read': False,
    }
    dump(O / 'MANIFEST.json', manifest)
    allfiles = [p for p in O.rglob('*') if p.is_file() and p.name != 'SHA256.json']
    dump(O / 'SHA256.json', {str(p.relative_to(O)): sha(p) for p in sorted(allfiles)})
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['--freeze']:
        freeze()
    elif sys.argv[1:] == ['--build']:
        build()
    else:
        raise SystemExit('use --freeze or --build')
