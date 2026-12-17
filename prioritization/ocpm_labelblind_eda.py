"""Label-free EDA and preliminary v2 evidence using frozen global witnesses.

The output is exploratory and does not select features using any AML label.
"""
import hashlib
import json
import time
from pathlib import Path

import duckdb

R=Path(__file__).resolve().parents[1]
O=R/'outputs/amlworld_ocpm_eda_features_v2_labelblind_v1'
SOURCES=[
 'outputs/amlworld_ocpm_global_segment_00001_02033_v1',
 'outputs/amlworld_ocpm_streaming_preflight_v2',
 'outputs/amlworld_ocpm_global_segment_04034_60663_v1',
 'outputs/amlworld_ocpm_global_nullsafe_segment_16234_60663_v1',
 'outputs/amlworld_ocpm_global_nullsafe_segment_55234_60663_v4',
]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def q(x):return "'"+str(x).replace("'","''")+"'"
def main():
 assert not O.exists();started=time.monotonic()
 master=R/'outputs/amlworld_ocpm_global_final_frozen_v1/FINAL_MANIFEST.json'
 for x in json.loads(master.read_text())['artifacts'].values():assert sha(R/x['path'])==x['sha256'],x['path']
 frozen=json.loads((R/'outputs/amlworld_ocpm_global_final_audit_v1/ARTIFACT_SHA256.json').read_text())
 for path,digest in frozen.items():assert sha(R/path)==digest,path
 batches=[b for s in SOURCES for b in sorted((R/s/'batches').iterdir())];assert len(batches)==608
 files=lambda name:'['+','.join(q(b/name) for b in batches)+']'
 O.mkdir();c=duckdb.connect();c.execute("SET memory_limit='4GB'");c.execute('SET threads=4');c.execute("SET temp_directory='scratch/ocpm_labelblind_eda_v2'")
 c.execute('CREATE TEMP VIEW roster AS SELECT candidate_id,account_id,phase3_rank,validation_fold FROM read_parquet('+q(R/'outputs/amlworld_ocpm_global_generation_plan_v2/GLOBAL_ROSTER_LABEL_FREE.parquet')+')')
 c.execute('CREATE TEMP TABLE edge AS SELECT txid,minute,source,target FROM read_parquet('+q(R/'outputs/amlworld_account_event_ocel_v1/full/transaction_edges.parquet')+") WHERE minute>=TIMESTAMP '2022-09-02' AND minute<TIMESTAMP '2022-09-18 16:19:00'")
 c.execute('CREATE TEMP VIEW witness AS SELECT account_id,anchor_txid,CAST(anchor_minute AS TIMESTAMP) t,overlap_group,variant_class,prior_txids,outbound_txids FROM read_parquet('+files('ANCHOR_EXECUTION_WITNESSES.parquet')+',union_by_name=true)')
 c.execute('CREATE TEMP VIEW status AS SELECT account_id,anchor_txid,prior_scope_complete,post_scope_complete,prior_state,out_state,joint_state,variant_resolved,computation_limit_reason FROM read_parquet('+files('ANCHOR_STATUS.parquet')+',union_by_name=true)')
 c.execute('CREATE TEMP VIEW fi AS SELECT account_id,txid FROM read_parquet('+q(R/'outputs/amlworld_phase3_first_paired_v1/fan_in_context_v1/fi_episode_tx_evidence.parquet')+')')
 c.execute('''CREATE TEMP TABLE an AS SELECT w.*,s.prior_scope_complete,s.post_scope_complete,s.prior_state,s.out_state,s.joint_state,s.variant_resolved,s.computation_limit_reason,
  (fi.txid IS NOT NULL) in_fi,(w.t>TIMESTAMP '2022-09-02') prior_opportunity,(w.t<TIMESTAMP '2022-09-18 16:18:00') post_opportunity
  FROM witness w JOIN status s USING(account_id,anchor_txid) LEFT JOIN fi ON fi.account_id=w.account_id AND fi.txid=w.anchor_txid''')
 assert c.execute('SELECT count(*),count(distinct account_id) FROM an').fetchone()==(1293733,60663)
 assert c.execute('SELECT count(*) FROM (SELECT account_id,anchor_txid,count(*) n FROM an GROUP BY 1,2 HAVING n<>1)').fetchone()[0]==0
 print('anchor scope loaded',round(time.monotonic()-started,1),flush=True)
 c.execute('''CREATE TEMP TABLE direct AS WITH u AS (
  SELECT r.account_id,e.txid,CASE WHEN e.source=e.target THEN 'SELF' ELSE 'RECEIVE' END typ FROM roster r JOIN edge e ON e.target=r.account_id
  UNION ALL SELECT r.account_id,e.txid,'SEND' typ FROM roster r JOIN edge e ON e.source=r.account_id AND e.source<>e.target)
  SELECT account_id,count(*) direct_count,count(*) FILTER(WHERE typ='RECEIVE') inbound_count,count(*) FILTER(WHERE typ='SEND') outbound_count,count(*) FILTER(WHERE typ='SELF') self_count FROM u GROUP BY 1''')
 assert c.execute('SELECT count(*) FROM roster r JOIN direct d USING(account_id) WHERE d.inbound_count<>(SELECT count(*) FROM an WHERE account_id=r.account_id)').fetchone()[0]==0
 print('direct counts',round(time.monotonic()-started,1),flush=True)
 c.execute('''CREATE TEMP TABLE prior_refs AS WITH refs AS (SELECT account_id,anchor_txid,t,unnest(prior_txids) txid FROM an)
  SELECT r.account_id,r.anchor_txid,r.txid,date_diff('minute',e.minute,r.t) lag_min FROM refs r JOIN edge e USING(txid)''')
 c.execute('''CREATE TEMP TABLE out_refs AS WITH refs AS (SELECT account_id,anchor_txid,t,unnest(outbound_txids) txid FROM an)
  SELECT r.account_id,r.anchor_txid,r.txid,date_diff('minute',r.t,e.minute) lag_min FROM refs r JOIN edge e USING(txid)''')
 assert c.execute('SELECT count(*) FROM prior_refs WHERE lag_min<1 OR lag_min>1440').fetchone()[0]==0
 assert c.execute('SELECT count(*) FROM out_refs WHERE lag_min<1 OR lag_min>1440').fetchone()[0]==0
 print('strict witness references',round(time.monotonic()-started,1),flush=True)
 c.execute('CREATE TEMP TABLE out_unique AS SELECT account_id,txid,count(*) nrefs FROM out_refs GROUP BY 1,2')
 c.execute('''CREATE TEMP TABLE out_account AS SELECT account_id,count(*) unique_outs,count(*) FILTER(WHERE nrefs>1) shared_outs,sum(nrefs) out_references FROM out_unique GROUP BY 1''')
 c.execute('''CREATE TEMP TABLE prior_nearest AS SELECT account_id,anchor_txid,min(lag_min) lag FROM prior_refs GROUP BY 1,2''')
 c.execute('''CREATE TEMP TABLE out_nearest AS SELECT account_id,anchor_txid,min(lag_min) lag FROM out_refs GROUP BY 1,2''')
 c.execute('''CREATE TEMP TABLE time_account AS SELECT account_id,quantile_cont(p.lag,.5) median_nearest_prior_min,quantile_cont(o.lag,.5) median_nearest_out_min FROM an a LEFT JOIN prior_nearest p USING(account_id,anchor_txid) LEFT JOIN out_nearest o USING(account_id,anchor_txid) GROUP BY 1''')
 c.execute('''CREATE TEMP TABLE astat AS SELECT account_id,count(*) anchors,count(*) FILTER(WHERE in_fi) fi_anchors,
 count(*) FILTER(WHERE prior_opportunity) prior_opps,count(*) FILTER(WHERE post_opportunity) post_opps,count(*) FILTER(WHERE prior_opportunity AND post_opportunity) joint_opps,
 count(*) FILTER(WHERE prior_state='WITNESSED') prior_positive,count(*) FILTER(WHERE out_state='WITNESSED') out_positive,count(*) FILTER(WHERE joint_state='WITNESSED') joint_positive,
 count(*) FILTER(WHERE prior_scope_complete AND post_scope_complete) full_window_anchors,count(*) FILTER(WHERE variant_resolved) resolved_anchors,
 count(*) FILTER(WHERE prior_scope_complete AND post_scope_complete AND variant_resolved) complete_resolved_anchors,
 count(DISTINCT variant_class) FILTER(WHERE prior_scope_complete AND post_scope_complete AND variant_resolved) complete_resolved_variants,
 count(DISTINCT overlap_group) FILTER(WHERE prior_scope_complete AND post_scope_complete AND variant_resolved) complete_resolved_groups,
 count(*) FILTER(WHERE NOT variant_resolved) unresolved_anchors FROM an GROUP BY 1''')
 c.execute('CREATE TEMP VIEW transition AS SELECT account_id,object_account,from_txid,to_txid,from_role,to_role FROM read_parquet('+files('ROLE_TRANSITION_WITNESSES.parquet')+',union_by_name=true)')
 c.execute('''CREATE TEMP TABLE trans_count AS SELECT account_id,count(*) observed_unique_transitions,count(DISTINCT (from_role,to_role)) role_transition_types FROM transition GROUP BY 1''')
 c.execute('''CREATE TEMP TABLE complete_groups AS SELECT account_id,overlap_group,min(t) first_t,max(t) last_t FROM an WHERE prior_scope_complete AND post_scope_complete AND variant_resolved GROUP BY 1,2''')
 c.execute('''CREATE TEMP TABLE pair_opps AS SELECT x.account_id,count(*) opportunities FROM complete_groups x JOIN complete_groups y ON x.account_id=y.account_id AND x.overlap_group<y.overlap_group AND (x.last_t>y.first_t+INTERVAL 48 HOUR OR y.last_t>x.first_t+INTERVAL 48 HOUR) GROUP BY 1''')
 c.execute('CREATE TEMP VIEW rec AS SELECT account_id,anchor_a,anchor_b,group_a,group_b FROM read_parquet('+files('RECURRENCE_WITNESSES.parquet')+',union_by_name=true)')
 c.execute('''CREATE TEMP TABLE repeats AS SELECT r.account_id,count(DISTINCT (least(r.group_a,r.group_b),greatest(r.group_a,r.group_b))) matching_group_pairs FROM rec r
 JOIN an x ON r.account_id=x.account_id AND r.anchor_a=x.anchor_txid JOIN an y ON r.account_id=y.account_id AND r.anchor_b=y.anchor_txid
 WHERE x.prior_scope_complete AND x.post_scope_complete AND x.variant_resolved AND y.prior_scope_complete AND y.post_scope_complete AND y.variant_resolved GROUP BY 1''')
 c.execute('''CREATE TEMP TABLE candidates AS SELECT r.candidate_id,r.account_id,r.phase3_rank,r.validation_fold,d.direct_count,d.inbound_count,d.outbound_count,d.self_count,s.* EXCLUDE(account_id),
 coalesce(o.unique_outs,0) unique_observed_out_tx,coalesce(o.shared_outs,0) shared_observed_out_tx,coalesce(o.out_references,0) outbound_anchor_tx_references,
 coalesce(t.observed_unique_transitions,0) observed_unique_transitions,coalesce(t.role_transition_types,0) role_transition_types,
 coalesce(p.opportunities,0) complete_group_pair_opportunities,coalesce(k.matching_group_pairs,0) complete_matching_group_pairs,
 s.prior_positive::DOUBLE/nullif(s.prior_opps,0) v2_observed_prior_fraction,
 s.out_positive::DOUBLE/nullif(s.post_opps,0) v2_observed_out_fraction,
 s.joint_positive::DOUBLE/nullif(s.joint_opps,0) v2_observed_joint_fraction,
 o.shared_outs::DOUBLE/nullif(o.unique_outs,0) v2_shared_physical_out_fraction,
 v.median_nearest_prior_min v2_median_nearest_prior_minutes,v.median_nearest_out_min v2_median_nearest_out_minutes,
 coalesce(t.observed_unique_transitions,0)::DOUBLE/nullif(s.resolved_anchors,0) v2_observed_transition_edges_per_resolved_anchor,
 coalesce(k.matching_group_pairs,0)::DOUBLE/nullif(p.opportunities,0) v2_complete_window_repeat_fraction,
 s.full_window_anchors::DOUBLE/nullif(s.anchors,0) coverage_complete_window_fraction,s.unresolved_anchors::DOUBLE/nullif(s.anchors,0) computation_unresolved_anchor_fraction
 FROM roster r JOIN direct d USING(account_id) JOIN astat s USING(account_id) LEFT JOIN out_account o USING(account_id) LEFT JOIN time_account v USING(account_id)
 LEFT JOIN trans_count t USING(account_id) LEFT JOIN pair_opps p USING(account_id) LEFT JOIN repeats k USING(account_id)''')
 assert c.execute('SELECT count(*),count(distinct account_id) FROM candidates').fetchone()==(60663,60663)
 assert c.execute('SELECT count(*) FROM candidates WHERE complete_matching_group_pairs>complete_group_pair_opportunities').fetchone()[0]==0
 assert c.execute('SELECT count(*) FROM candidates WHERE v2_observed_prior_fraction>1 OR v2_observed_out_fraction>1 OR v2_observed_joint_fraction>1 OR v2_shared_physical_out_fraction>1 OR v2_complete_window_repeat_fraction>1').fetchone()[0]==0
 c.execute('COPY (SELECT * FROM candidates ORDER BY phase3_rank) TO '+q(O/'ACCOUNT_CANDIDATES.parquet')+' (FORMAT PARQUET)')
 cols=['anchors','direct_count','inbound_count','outbound_count','fi_anchors','full_window_anchors','resolved_anchors','unique_observed_out_tx','shared_observed_out_tx','outbound_anchor_tx_references','complete_resolved_variants','role_transition_types','observed_unique_transitions','complete_group_pair_opportunities','complete_matching_group_pairs']
 dist={}
 for col in cols:
  row=c.execute(f'SELECT count({col}),min({col}),quantile_cont({col},[.25,.5,.75,.9,.99]),max({col}) FROM candidates').fetchone();dist[col]={'n':row[0],'min':row[1],'quantiles_25_50_75_90_99':row[2],'max':row[3]}
 times={}
 for n,table in [('prior_relations','prior_refs'),('out_relations','out_refs'),('nearest_prior_per_anchor','prior_nearest'),('nearest_out_per_anchor','out_nearest')]:
  col='lag_min' if table.endswith('refs') else 'lag';row=c.execute(f'SELECT count(*),min({col}),approx_quantile({col},[.1,.25,.5,.75,.9,.99]),max({col}) FROM {table}').fetchone();times[n]={'count':row[0],'min':row[1],'approx_quantiles_10_25_50_75_90_99':row[2],'max':row[3]}
 cohorts={}
 for name,pred in [('all','TRUE'),('fi','in_fi'),('outside_fi','NOT in_fi')]:
  row=c.execute(f"SELECT count(*),count(distinct account_id),count(*) FILTER(WHERE prior_state='WITNESSED'),count(*) FILTER(WHERE out_state='WITNESSED'),count(*) FILTER(WHERE joint_state='WITNESSED'),count(*) FILTER(WHERE prior_scope_complete AND post_scope_complete) FROM an WHERE {pred}").fetchone();cohorts[name]=dict(zip(['anchors','accounts','prior_witness','out_witness','joint_witness','full_window'],row))
 feats=[x[0] for x in c.execute('DESCRIBE candidates').fetchall() if x[0].startswith('v2_')]
 feature_summary={}
 for x in feats:
  row=c.execute(f'SELECT count({x}),count(*) FILTER(WHERE {x}=0),count(*) FILTER(WHERE {x}>0),min({x}),quantile_cont({x},[.25,.5,.75,.9,.99]),max({x}) FROM candidates').fetchone();feature_summary[x]={'nonnull':row[0],'zero':row[1],'positive':row[2],'min':row[3],'quantiles_25_50_75_90_99':row[4],'max':row[5]}
 summary={'accounts':60663,'anchors':1293733,'account_distribution':dist,'lag_distributions_minutes':times,'fi_vs_all':cohorts,'feature_distributions':feature_summary,
  'out_reference_summary':dict(zip(['references','account_distinct_outbound_tx','shared_outbound_account_tx'],c.execute('SELECT sum(outbound_anchor_tx_references),sum(unique_observed_out_tx),sum(shared_observed_out_tx) FROM candidates').fetchone())),
  'distinct_tx_scope':'unique per focal account; not globally independent execution','quantile_note':'lag quantiles approximate; individual lags exact integer minutes','limitations':['partial-window observed counts are lower bounds, not confirmed absences','transitions are observed directly-follows and may change with additional events','variants compare exact observed structures within account; not economic execution independence','no labels read, no training','no automatic time-window tuning'],'elapsed_seconds':round(time.monotonic()-started,3),'labels_read':False,'training':False,'api_calls':0}
 (O/'EDA_SUMMARY.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
 (O/'SHA256.json').write_text(json.dumps({p.name:sha(p) for p in O.iterdir() if p.is_file()},indent=2)+'\n')
 print('DONE',json.dumps({'elapsed_seconds':summary['elapsed_seconds'],'features':feats,'output':str(O)},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
