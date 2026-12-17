"""Build 82 Fan-in process features from label-free execution witnesses."""
import hashlib
import json
import runpy
import time
from pathlib import Path

import duckdb

R = Path(__file__).resolve().parents[1]
# The dataset adapters bind the following output path before execution.
O=R/'outputs/amlworld_ocpm_rich_v3_features_v1'
assert not O.exists()

def sha(p):
    """Hash the exported block and the feature contract."""
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def q(x):
    """Quote a path for DuckDB SQL."""
    return "'" + str(x).replace("'", "''") + "'"

contract=json.loads((R/'config/rich_columns.json').read_text())
assert len(contract['columns'])==82
roots=['amlworld_ocpm_global_segment_00001_02033_v1','amlworld_ocpm_streaming_preflight_v2','amlworld_ocpm_global_segment_04034_60663_v1','amlworld_ocpm_global_nullsafe_segment_16234_60663_v1','amlworld_ocpm_global_nullsafe_segment_55234_60663_v4']
batches=[b for s in roots for b in sorted((R/'outputs'/s/'batches').iterdir())]
assert len(batches)==608
files=lambda n:'['+','.join(q(b/n) for b in batches)+']'
O.mkdir()
c=duckdb.connect()
c.execute('SET threads=4')
c.execute("SET memory_limit='4GB'")
c.execute("SET temp_directory='scratch/ocpm_rich_v3'")
if O.parent.name == "amlworld_hi_medium_validation_v1":
    c.execute("SET max_temp_directory_size='32GB'")
start=time.monotonic()
graph=R/'outputs/amlworld_account_event_ocel_v1/full/transaction_edges.parquet'
c.execute('CREATE TEMP TABLE edge AS SELECT txid,minute,source,target,paid,pcurrency,received,rcurrency FROM read_parquet('+q(graph)+')')
c.execute('''CREATE TEMP TABLE transitions AS SELECT t.account_id,t.object_account,t.from_txid,t.to_txid,t.from_role,t.to_role,a.minute from_minute,b.minute to_minute,
 CASE WHEN t.account_id=t.object_account THEN 'focal' ELSE 'sender' END actor,
 (CASE WHEN t.from_role='Receive' THEN 'R' ELSE 'S' END)||(CASE WHEN t.to_role='Receive' THEN 'R' ELSE 'S' END) typ,
 date_diff('minute',a.minute,b.minute) lag_min FROM read_parquet('''+files('ROLE_TRANSITION_WITNESSES.parquet')+''',union_by_name=true) t JOIN edge a ON t.from_txid=a.txid JOIN edge b ON t.to_txid=b.txid''')
assert c.execute('select count(*),count(*) filter(where lag_min<=0) from transitions').fetchone()==(6021930,0)
c.execute('COPY (SELECT * FROM transitions ORDER BY account_id,object_account,from_minute,to_minute,from_txid,to_txid) TO '+q(O/'ROLE_TRANSITION_EVENTS.parquet')+' (FORMAT PARQUET)')
c.execute('''CREATE TEMP TABLE rg AS SELECT account_id,actor,typ,count(*) n,count(DISTINCT object_account) actors,quantile_cont(lag_min,[.25,.50,.75,.90]) qs FROM transitions GROUP BY 1,2,3''')
c.execute("CREATE TEMP TABLE rt AS SELECT account_id,sum(n) FILTER(WHERE actor='focal') focal_total,sum(n) FILTER(WHERE actor='sender') sender_total FROM rg GROUP BY 1")

expr = []
for actor in ('focal', 'sender'):
    for typ in ('RR', 'RS', 'SR', 'SS'):
        tag = f'{actor}_{typ}'
        pred = f"actor='{actor}' AND typ='{typ}'"
        for stat, sql in [
            ('count', f'coalesce(max(n) FILTER(WHERE {pred}),0)'),
            ('actors', f'coalesce(max(actors) FILTER(WHERE {pred}),0)'),
            ('lag_p25', f'max(qs[1]) FILTER(WHERE {pred})'),
            ('lag_p50', f'max(qs[2]) FILTER(WHERE {pred})'),
            ('lag_p75', f'max(qs[3]) FILTER(WHERE {pred})'),
            ('lag_p90', f'max(qs[4]) FILTER(WHERE {pred})'),
        ]:
            expr.append(f'{sql} AS rich_{tag}_{stat}')

c.execute('CREATE TEMP TABLE rolewide0 AS SELECT account_id,'+','.join(expr)+' FROM rg GROUP BY 1')

share = []
for actor in ('focal', 'sender'):
    for typ in ('RR', 'RS', 'SR', 'SS'):
        share.append(
            f"w.rich_{actor}_{typ}_count::DOUBLE/nullif(rt.{actor}_total,0) AS rich_{actor}_{typ}_share"
        )

c.execute('CREATE TEMP TABLE rolewide AS SELECT w.*,'+','.join(share)+' FROM rolewide0 w LEFT JOIN rt USING(account_id)')
print('role transitions retained',round(time.monotonic()-start,1),flush=True)
c.execute('CREATE TEMP VIEW w AS SELECT account_id,anchor_txid,CAST(anchor_minute AS TIMESTAMP) anchor_t,overlap_group,variant_class,physical_txids,outbound_txids FROM read_parquet('+files('ANCHOR_EXECUTION_WITNESSES.parquet')+',union_by_name=true)')
c.execute('CREATE TEMP VIEW st AS SELECT account_id,anchor_txid,prior_scope_complete,post_scope_complete,variant_resolved FROM read_parquet('+files('ANCHOR_STATUS.parquet')+',union_by_name=true)')
c.execute('CREATE TEMP TABLE classes AS SELECT DISTINCT w.account_id,w.overlap_group,w.variant_class FROM w JOIN st USING(account_id,anchor_txid) WHERE st.prior_scope_complete AND st.post_scope_complete AND st.variant_resolved AND w.variant_class IS NOT NULL')
c.execute('''CREATE TEMP TABLE class_counts AS SELECT account_id,variant_class,count(*) n FROM classes GROUP BY 1,2''')
c.execute('''CREATE TEMP TABLE class_stats AS SELECT account_id,count(*) classes,sum(n) memberships,max(n) max_n,sum(n*ln(n)) sum_nlogn FROM class_counts GROUP BY 1''')
c.execute('CREATE TEMP TABLE group_stats AS SELECT account_id,count(DISTINCT overlap_group) n_groups FROM classes GROUP BY 1')
c.execute('''CREATE TEMP TABLE variant AS SELECT cs.account_id,gs.n_groups,cs.memberships,cs.classes,cs.max_n,
 ln(cs.memberships)-cs.sum_nlogn/cs.memberships entropy FROM class_stats cs JOIN group_stats gs USING(account_id)''')
candidate=R/'outputs/amlworld_ocpm_eda_features_v2_labelblind_v1/ACCOUNT_CANDIDATES.parquet'
c.execute('CREATE TEMP VIEW cand AS SELECT candidate_id,account_id,phase3_rank,validation_fold,complete_resolved_anchors,complete_resolved_variants,complete_resolved_groups,complete_group_pair_opportunities,complete_matching_group_pairs FROM read_parquet('+q(candidate)+')')
assert c.execute('SELECT count(*) FROM cand LEFT JOIN variant v USING(account_id) WHERE complete_resolved_variants<>coalesce(v.classes,0) OR complete_resolved_groups<>coalesce(v.n_groups,0)').fetchone()[0]==0
print('exact structural classes grouped',round(time.monotonic()-start,1),flush=True)
master=R/'data/amlworld/HI-Small_accounts.csv'
c.execute("CREATE TEMP TABLE owners AS SELECT CAST(\"Bank ID\" AS BIGINT)::VARCHAR || ':' || \"Account Number\" account_id,nullif(trim(\"Entity ID\"),'') entity FROM read_csv("+q(master)+",all_varchar=true)")
c.execute('''CREATE TEMP TABLE links AS WITH z AS (SELECT account_id,anchor_txid,unnest(outbound_txids) out_tx FROM w)
 SELECT z.account_id,z.anchor_txid,z.out_tx,a.source sender,o.entity,a.received,a.rcurrency,b.paid,b.pcurrency,
        (a.target=z.account_id AND b.source=z.account_id AND a.source<>a.target
         AND b.source<>b.target AND date_diff('minute',a.minute,b.minute) BETWEEN 1 AND 1440)
        AS valid_link FROM z JOIN edge a ON z.anchor_txid=a.txid JOIN edge b ON z.out_tx=b.txid LEFT JOIN owners o ON a.source=o.account_id''')
integrity = runpy.run_path(str(R / "src/rich_integrity.py"))
outgroup_sql = """CREATE TEMP TABLE outgroup AS SELECT account_id,out_tx,count(*) refs,count(DISTINCT anchor_txid) anchors,count(DISTINCT sender) senders,count(DISTINCT entity) entities,count(*) FILTER(WHERE entity IS NULL) missing_owner,
 count(*) FILTER(WHERE rcurrency=pcurrency AND received>0 AND paid>0) same_currency_refs,
 sum(received) FILTER(WHERE rcurrency=pcurrency AND received>0 AND paid>0) same_currency_in,first(paid) paid FROM links GROUP BY 1,2"""
if O.parent.name == "amlworld_hi_medium_validation_v1":
    verified_links = integrity["partitioned_outgroups"](c, R / "scratch", outgroup_sql)
else:
    verified_links = integrity["check_links"](c, R / "scratch")
    assert verified_links == 27695324
    c.execute(outgroup_sql)
assert c.execute('SELECT count(*) FROM outgroup WHERE refs<>anchors').fetchone()[0]==0
c.execute('''CREATE TEMP TABLE outstats AS SELECT account_id,count(*) total,count(*) FILTER(WHERE anchors>1) multianchor,count(*) FILTER(WHERE senders>1) multisender,
 avg(senders) sender_mean,max(senders) sender_max,count(*) FILTER(WHERE senders>1 AND missing_owner=0) owner_valid,
 avg(1-entities::DOUBLE/senders) FILTER(WHERE senders>1 AND missing_owner=0) owner_compression,
 avg(CAST(entities<senders AS DOUBLE)) FILTER(WHERE senders>1 AND missing_owner=0) owner_merged,
 avg(CAST(missing_owner>0 AS DOUBLE)) owner_missing,count(*) FILTER(WHERE same_currency_refs>0 AND paid>0) currency_groups,
 quantile_cont(ln(1+same_currency_in/paid),[.25,.50,.75]) FILTER(WHERE same_currency_refs>0 AND paid>0) amt_q
 FROM outgroup GROUP BY 1''')
print('shared physical outgroups',round(time.monotonic()-start,1),flush=True)
c.execute('''CREATE TEMP TABLE same_minute AS WITH z AS (SELECT account_id,anchor_txid,anchor_t,unnest(physical_txids) txid FROM w)
 SELECT z.account_id,count(DISTINCT z.anchor_txid) n FROM z JOIN edge e ON z.txid=e.txid WHERE z.txid<>z.anchor_txid AND e.minute=z.anchor_t GROUP BY 1''')
c.execute('CREATE TEMP VIEW roster AS SELECT candidate_id,account_id,phase3_rank,validation_fold FROM read_parquet('+q(R/'outputs/amlworld_ocpm_global_generation_plan_v2/GLOBAL_ROSTER_LABEL_FREE.parquet')+')')

role_names = contract['feature_groups']['role']
select = []
for name in role_names:
    fill = (
        'NULL' if name.endswith(('_share', '_lag_p25', '_lag_p50', '_lag_p75', '_lag_p90')) else '0'
    )
    select.append(('coalesce(r.' + name + ',' + fill + ')') + ' AS ' + name)
more = {
    'rich_out_multianchor_count': 'coalesce(o.multianchor,0)',
    'rich_out_multisender_count': 'coalesce(o.multisender,0)',
    'rich_out_multisender_share': 'o.multisender::DOUBLE/nullif(o.total,0)',
    'rich_out_sender_accounts_mean': 'o.sender_mean',
    'rich_out_sender_accounts_max': 'o.sender_max',
    'rich_out_valid_owner_groups': 'coalesce(o.owner_valid,0)',
    'rich_out_owner_compression_mean': 'o.owner_compression',
    'rich_out_owner_merged_share': 'o.owner_merged',
    'rich_out_owner_missing_share': 'o.owner_missing',
    'rich_out_same_currency_groups': 'coalesce(o.currency_groups,0)',
    'rich_out_same_currency_share': 'o.currency_groups::DOUBLE/nullif(o.total,0)',
    'rich_out_log_candidate_amount_ratio_p25': 'o.amt_q[1]',
    'rich_out_log_candidate_amount_ratio_p50': 'o.amt_q[2]',
    'rich_out_log_candidate_amount_ratio_p75': 'o.amt_q[3]',
    'rich_complete_resolved_anchors': 'ca.complete_resolved_anchors',
    'rich_complete_overlap_groups': 'ca.complete_resolved_groups',
    'rich_group_variant_memberships': 'coalesce(v.memberships,0)',
    'rich_distinct_variants': 'ca.complete_resolved_variants',
    'rich_variant_per_group': 'v.classes::DOUBLE/nullif(v.n_groups,0)',
    'rich_variant_group_entropy': 'v.entropy',
    'rich_variant_group_entropy_normalized': 'CASE WHEN v.classes>1 THEN v.entropy/ln(v.classes) WHEN v.classes=1 THEN 0 ELSE NULL END',
    'rich_variant_dominant_membership_share': 'v.max_n::DOUBLE/nullif(v.memberships,0)',
    'rich_complete_pair_opportunities': 'ca.complete_group_pair_opportunities',
    'rich_complete_matching_pairs': 'ca.complete_matching_group_pairs',
    'rich_anchor_same_minute_other_count': 'coalesce(sm.n,0)',
    'rich_anchor_same_minute_fraction': 'coalesce(sm.n,0)::DOUBLE/nullif(base.anchors,0)',
}

c.execute('CREATE TEMP VIEW base AS SELECT candidate_id,account_id,anchors FROM read_parquet('+q(candidate)+')')

select += [
    'CAST(' + more[x] + ' AS DOUBLE) AS ' + x
    for x in contract['feature_groups']['unique_out_interaction']
    + contract['feature_groups']['variant']
    + contract['feature_groups']['same_minute']
]
c.execute(
    '''CREATE TEMP TABLE final AS SELECT roster.candidate_id,roster.account_id,roster.phase3_rank,roster.validation_fold,'''
    + ','.join(select)
    + ''' FROM roster LEFT JOIN rolewide r USING(account_id) LEFT JOIN outstats o USING(account_id) LEFT JOIN variant v USING(account_id) JOIN cand ca USING(candidate_id,account_id,phase3_rank,validation_fold) LEFT JOIN same_minute sm USING(account_id) JOIN base USING(candidate_id,account_id) ORDER BY roster.phase3_rank'''
)

cols=contract['columns']
assert c.execute('SELECT count(*),count(DISTINCT account_id) FROM final').fetchone()==(60663,60663)
assert [x[0] for x in c.execute('DESCRIBE final').fetchall()][4:]==cols

selectnum = ','.join('CAST("' + x + '" AS DOUBLE) AS "' + x + '"' for x in cols)
c.execute(
    'COPY (SELECT account_id,'
    + selectnum
    + ' FROM final ORDER BY phase3_rank) TO '
    + q(O / 'EXTRA_FEATURES_82.parquet')
    + ' (FORMAT PARQUET)'
)
counts = c.execute(
    'SELECT ' + ','.join('count("' + x + '")' for x in cols) + ' FROM final'
).fetchone()
infs = c.execute(
    'SELECT ' + ','.join('count(*) FILTER(WHERE isinf("' + x + '"))' for x in cols) + ' FROM final'
).fetchone()
assert not any(infs)

summary = {
    'accounts': c.execute('SELECT count(*) FROM final').fetchone()[0],
    'features': len(cols),
    'transition_events_retained': c.execute('SELECT count(*) FROM transitions').fetchone()[0],
    'outbound_anchor_relations': verified_links,
    'same_minute_checked': True,
    'nonnull': dict(zip(cols, counts)),
    'input_contract_sha256': sha(R / 'config/rich_columns.json'),
    'elapsed_seconds': round(time.monotonic() - start, 2),
    'labels_read': False,
    'training': False,
    'api_calls': 0,
    'note': 'Account features summarize observed transfers and selected-event transitions.',
}

(O / 'SUMMARY.json').write_text(json.dumps(summary, indent=2) + '\n')
(O / 'SHA256.json').write_text(
    json.dumps({p.name: sha(p) for p in O.iterdir() if p.is_file()}, indent=2) + '\n'
)
print(
    'DONE',
    json.dumps(
        {'accounts': summary['accounts'], 'features': len(cols), 'elapsed_seconds': summary['elapsed_seconds']}
    ),
    flush=True,
)
