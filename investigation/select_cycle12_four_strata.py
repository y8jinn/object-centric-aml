#!/usr/bin/env python3
"""Freeze label-blind Cycle-12 four-stratum investigation selection."""
import hashlib,json,sys
from collections import Counter
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'outputs/amlworld_cycle12_four_strata_selection_v2';SRC=R/'outputs/amlworld_cycle_role_object_variant_development_v1/OOF_PAIRED.parquet';OLD=R/'outputs/amlworld_cycle12_evidence_investigation_ready_offline_v3'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n')
def freeze():
 assert not O.exists();O.mkdir(mode=0o700)
 policy={'status':'LABEL_BLIND_SELECTION_POLICY_FROZEN_BEFORE_ROSTER','source_oof_sha256':sha(SRC),'previous_packets_sha256_manifest':sha(OLD/'SHA256.json'),'script_sha256':sha(Path(__file__)),'cohort':'565 frozen 3-hop candidate accounts, original strong groups, original OOF Context and 12 Process; K28','rank':'descending saved OOF score, account_id ascending as exact tie-break','strata':'process-only 2 all; context-only 2 all; both-selected 12; both-outside 12','fixed_four':'include all 2+2 first; no exclusions based on outcome, previous exposure or response','boundary_distance':'abs(context_rank-28)+abs(process_rank-28); ties context_rank, process_rank, account_id','both_selected_rule':'greedily choose from the full both-top pool: prefer currently least-represented strong group counting already selected four accounts, then smaller boundary_distance, context_rank, process_rank and account_id; update group counts on each choice','both_outside_rule':'first take 36 nearest both-outside accounts by fixed boundary ordering, then greedily choose 12 preferring least-represented strong group counting all prior selected accounts, then fixed boundary ordering; never select outside this predeclared near-boundary pool','group_caveat':'shared strong group is a dependence marker, not proof of independent executions; group diversity selection is label-free, not independent validation','no_labels':True,'no_patterns':True,'no_aml_truth':True,'no_model_training':True,'no_api':True}
 dump(O/'SELECTION_CONTRACT.json',policy);dump(O/'SELECTION_CONTRACT_SHA256.json',{'SELECTION_CONTRACT.json':sha(O/'SELECTION_CONTRACT.json')});print('SELECTION CONTRACT FROZEN',flush=True)
def select():
 assert not (O/'ROSTER_CUSTODIAN.json').exists();d=json.loads((O/'SELECTION_CONTRACT.json').read_text());assert sha(O/'SELECTION_CONTRACT.json')==json.loads((O/'SELECTION_CONTRACT_SHA256.json').read_text())['SELECTION_CONTRACT.json'] and sha(SRC)==d['source_oof_sha256'] and sha(Path(__file__))==d['script_sha256']
 q=pd.read_parquet(SRC,columns=['account_id','strong_group','fold','CONTEXT','ROLE_OBJECT_VARIANT_12','top_CONTEXT','top_ROLE_OBJECT_VARIANT_12'])
 assert len(q)==565 and q.account_id.is_unique
 for score,col in [('CONTEXT','context_rank'),('ROLE_OBJECT_VARIANT_12','process_rank')]:
  order=np.lexsort((q.account_id.to_numpy(str),-q[score].to_numpy()));r=np.empty(len(q),int);r[order]=np.arange(1,len(q)+1);q[col]=r
 assert (q.top_CONTEXT==(q.context_rank<=28)).all() and (q.top_ROLE_OBJECT_VARIANT_12==(q.process_rank<=28)).all()
 a=q.context_rank<=28;b=q.process_rank<=28;q['selection_group']=np.select([~a&b,a&~b,a&b,~a&~b],['PROCESS_ONLY','CONTEXT_ONLY','BOTH_TOP','BOTH_OUT'],default='UNCLASSIFIED');q['boundary_distance']=(q.context_rank-28).abs()+(q.process_rank-28).abs()
 key=['boundary_distance','context_rank','process_rank','account_id'];fixed=pd.concat([q[q.selection_group.eq('PROCESS_ONLY')].sort_values(key),q[q.selection_group.eq('CONTEXT_ONLY')].sort_values(key)]);assert fixed.selection_group.value_counts().to_dict()=={'PROCESS_ONLY':2,'CONTEXT_ONLY':2}
 chosen=fixed.to_dict('records');used=Counter(x['strong_group'] for x in chosen)
 for group in ['BOTH_TOP','BOTH_OUT']:
  pool=q[q.selection_group.eq(group)].sort_values(key)
  if group=='BOTH_OUT':pool=pool.head(36)
  pool=pool.to_dict('records');assert len(pool)>=12
  for _ in range(12):
   pool.sort(key=lambda r:(used[r['strong_group']],r['boundary_distance'],r['context_rank'],r['process_rank'],r['account_id']))
   row=pool.pop(0);chosen.append(row);used[row['strong_group']]+=1
 roster=[];old={x['account_id']:x for x in json.loads((OLD/'ROSTER_CUSTODIAN.json').read_text())}
 for x in chosen:
  a=x['account_id'];case='CYC12-'+hashlib.sha256(a.encode()).hexdigest()[:12].upper()
  roster.append({'case_id':case,'account_id':a,'strong_group':x['strong_group'],'original_fold':int(x['fold']),'selection_group':x['selection_group'],'context_rank':int(x['context_rank']),'process_rank':int(x['process_rank']),'boundary_distance':int(x['boundary_distance']),'reuses_previous_packet':a in old})
 assert len(roster)==28 and len({x['account_id'] for x in roster})==28 and Counter(x['selection_group'] for x in roster)=={'PROCESS_ONLY':2,'CONTEXT_ONLY':2,'BOTH_TOP':12,'BOTH_OUT':12}
 dump(O/'ROSTER_CUSTODIAN.json',roster)
 out={'cases':28,'selection_counts':dict(Counter(x['selection_group'] for x in roster)),'unique_groups':len(set(x['strong_group'] for x in roster)),'group_counts':dict(used),'previous_packet_reuse_cases':sum(x['reuses_previous_packet'] for x in roster),'new_packet_cases':sum(not x['reuses_previous_packet'] for x in roster),'both_out_candidate_pool':36,'both_out_max_boundary_distance':max(x['boundary_distance'] for x in roster if x['selection_group']=='BOTH_OUT'),'labels_or_llm_results_read':False,'original_oof_modified':False,'model_training':False,'api_calls':0}
 dump(O/'SUMMARY.json',out);dump(O/'SHA256.json',{p.name:sha(p) for p in sorted(O.iterdir()) if p.is_file() and p.name!='SHA256.json'});print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':
 if sys.argv[1:]==['--freeze']:freeze()
 elif sys.argv[1:]==['--select']:select()
 else:raise SystemExit('use --freeze or --select')
