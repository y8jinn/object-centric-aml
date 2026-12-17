#!/usr/bin/env python3
"""Label-blind, distinct-event Cycle process evidence on frozen account/fold scope."""
import hashlib,json,sys,time
from collections import defaultdict
from pathlib import Path
import duckdb,numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'outputs/amlworld_cycle_crosslength_process_development_v1';M=R/'outputs/amlworld_cycle_multihop_2to7_recovery_development_v1';P=R/'outputs/amlworld_cycle3_fullwindow_process_v3_1_development_v1';S=R/'outputs/amlworld_cycle_documented_population_v1/SPLITS.parquet';TX=R/'outputs/amlworld_account_event_ocel_v1/full/transaction_edges.parquet';OWN=R/'data/amlworld/HI-Small_accounts.csv';G=R/'outputs/amlworld_gfp_account_safe_v1/account_gfp.parquet';C=R/'outputs/amlworld_cycle_documented_generalized_context_v1/CONTEXT.parquet';CFG=R/'config/cycle_5hop_context_protocol_v1.json';EDGE_CAP=2000000;PATH_CAP=20000
FEATURES=['cyx_search_complete','cyx_observed_path_count_lower','cyx_unique_cycle_tx_count_lower','cyx_counterparty_account_count_lower','cyx_counterparty_entity_count_lower','cyx_counterparty_entities_per_account','cyx_distinct_length_count_lower','cyx_focal_SR_pair_count_lower','cyx_focal_RS_pair_count_lower','cyx_focal_SR_pair_fraction','cyx_focal_SR_gap_median_min','cyx_focal_RS_gap_median_min','cyx_peer_RS_pair_count_lower','cyx_peer_RS_gap_median_min','cyx_peer_same_currency_fraction','cyx_peer_comparable_amount_ratio_median','cyx_path_span_per_hop_median','cyx_nonoverlap_path_windows_lower','cyx_structural_variants_lower','cyx_same_variant_disjoint_windows']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def enum_paths(focal,events,edge_cap=EDGE_CAP,path_cap=PATH_CAP):
 """Earliest-TX chronological DFS; one strictly ordered simple 2–7 hop path."""
 by=defaultdict(list)
 for e in events:
  if e['source']!=e['target']:by[e['source']].append(e)
 for a in by:by[a].sort(key=lambda e:(e['minute'],e['txid']))
 paths=[];steps=0;stopped=False
 def go(start,node,used,path):
  nonlocal steps,stopped
  for e in by[node]:
   if stopped:return
   steps+=1
   if steps>edge_cap:stopped=True;return
   if e['minute']<=path[-1]['minute']:continue
   dst=e['target'];h=len(path)+1
   if dst==start:
    if 2<=h<=7 and focal in used:
     paths.append(path+[e])
     if len(paths)>=path_cap:stopped=True;return
    continue
   if h>=7 or dst in used:continue
   go(start,dst,used|{dst},path+[e])
 for e in sorted(events,key=lambda q:(q['minute'],q['txid'])):
  if stopped:break
  if e['source']!=e['target']:go(e['source'],e['target'],{e['source'],e['target']},[e])
 keys=[tuple(int(e['txid']) for e in p) for p in paths];assert len(keys)==len(set(keys))
 return paths,steps,stopped
def nonoverlap(paths):
 """Optimal interval scheduling for strictly disjoint observed time windows."""
 end=None;n=0
 for p in sorted(paths,key=lambda z:(z[-1]['minute'],z[0]['minute'],tuple(e['txid'] for e in z))):
  if end is None or p[0]['minute']>end:n+=1;end=p[-1]['minute']
 return n
def variant(path,focal,owners):
 """Exact canonical form of strict directed simple cycle (not full OCEL graph)."""
 seq=[e['source'] for e in path]
 if any(not owners.get(a) for a in seq):return None
 mapping={};entity=[]
 for a in seq:
  v=owners[a]
  if v not in mapping:mapping[v]=len(mapping)
  entity.append(mapping[v])
 return (len(path),seq.index(focal),tuple(entity))
def calculate(focal,paths,complete,owners):
 """Lower bounds for observed paths; ratios/medians NULL for incomplete search."""
 root_sr={};root_rs={};peer_rs={};partners=set();txids=set();patterns=defaultdict(list);owner_complete=True
 for path in paths:
  actors=[e['source'] for e in path];partners.update(a for a in actors if a!=focal);txids.update(int(e['txid']) for e in path)
  for a in actors:
   participation=[e for e in path if a in (e['source'],e['target'])];assert len(participation)==2;before,after=participation;typ=('S' if before['source']==a else 'R')+('S' if after['source']==a else 'R');assert typ in ('SR','RS');key=(a,int(before['txid']),int(after['txid']));gap=float((after['minute']-before['minute']).total_seconds()/60);record=(gap,before,after)
   if a==focal:(root_sr if typ=='SR' else root_rs)[key]=record
   elif typ=='RS':peer_rs[key]=record
  v=variant(path,focal,owners)
  if v is None:owner_complete=False
  else:patterns[v].append(path)
 valid_owner=all(owners.get(a) for a in partners);entities={owners[a] for a in partners} if valid_owner else set();comp=[(a,b) for gap,a,b in peer_rs.values() if a['rcurrency']==b['pcurrency'] and a['received']>0 and b['paid']>0];amount=[min(a['received'],b['paid'])/max(a['received'],b['paid']) for a,b in comp];med=lambda a:float(np.median(a)) if complete and len(a) else None;eligible=len(root_sr)+len(root_rs);nw=nonoverlap(paths);varcounts=len(patterns) if owner_complete else None
 vals=[int(complete),len(paths),len(txids),len(partners),len(entities) if valid_owner else None,(len(entities)/len(partners)) if complete and valid_owner and partners else None,len({len(p) for p in paths}),len(root_sr),len(root_rs),len(root_sr)/eligible if complete and eligible else None,med([x[0] for x in root_sr.values()]),med([x[0] for x in root_rs.values()]),len(peer_rs),med([x[0] for x in peer_rs.values()]),len(comp)/len(peer_rs) if complete and peer_rs else None,med(amount),med([(p[-1]['minute']-p[0]['minute']).total_seconds()/60/len(p) for p in paths]),nw,varcounts,(int(any(nonoverlap(v)>=2 for v in patterns.values())) if complete and owner_complete and nw>=2 else None)]
 assert len(vals)==len(FEATURES);return dict(zip(FEATURES,vals))
def freeze():
 assert not O.exists();O.mkdir(mode=0o700)
 files=[Path(__file__),R/'src/test_cycle_execution_evidence.py',R/'src/validate_cycle_execution_evidence.py',R/'src/train_cycle_execution_evidence.py',R/'src/evaluate_bc_detection.py',R/'src/gfp_account_projection_baseline.py',CFG,S,TX,OWN,G,C,P/'CONTRACT.json',P/'PROCESS_FEATURES.parquet',P/'OOF_PAIRED.parquet',P/'EXECUTION_WITNESSES.parquet',M/'CONTRACT.json',M/'MULTIHOP_FEATURES.parquet',M/'OBSERVED_CYCLE_TX_PER_ACCOUNT.parquet',M/'SEARCH_STATUS.parquet']
 d={'status':'FROZEN_PRETRAIN_POSTHOC_DEVELOPMENT','task':'same documented CYCLE participant labels, 565 structural 3-hop candidates, original four strong-group folds and K=28; not independent due repeated prior development','feature_names':FEATURES,'path_source':'Use only recorded union of physical transactions from previous label-blind bounded 2–7-hop cycle search for each account, then independently enumerate strict chronological directed simple 2–7-hop cycles through that account. Prior complete and own complete means exact within source window; otherwise observed lower bound and ratios/medians NULL. This union is not the full world for incomplete searches.','features':'focal send→receive versus receive→send unique physical TX-pair roles; peer receive→send unique account/TX pairs and timing/currency/amount comparability; non-overlap windows; minimal simple-cycle owner/role structural variants; event/account/owner counts and completeness. Account/TX IDs only used to deduplicate and witness, never equality keys or model columns.','variant':'Exact canonical typed directed simple cycle with strict event order, hop count, focal location, owner equivalence; it is a path variant, not a full-neighborhood object-centric variant. Observed disjoint time windows do not prove independent economic activity.','risk':'No feature asserts same funds, intent, risk direction, or benignity. Currency ratio calculated only at a peer R→S when currencies match and both amounts positive; no FX inference.','missing':'Observed counts are lower bounds; completeness flag distinguishes incomplete search from observed zero. Ratios, medians, and exact repetition only when complete and relevant opportunities exist; owner unknown remains NULL.','models':'Fixed before outputs: original frozen GFP+Context and 3-hop Process reference OOF; train GFP+Context+new 20 and GFP+Context+original 58+new 20 on original folds, original XGBoost, fold seeds and train-median imputation. No tuning, selection on labels or repeated experiments.','overlap':'At least previously discovered cross-source 3hop/H7-local TX sharing exists; new features only use recorded cycle-path TX, not H7 surrounding local execution. Verify all known original 3hop-local and new path TX across original fold; indirect/GFP/Context lineage remains unproven.','api_calls':0,'source_sha256':{str(p.relative_to(R)):sha(p) for p in files}}
 save(O/'CONTRACT.json',d);save(O/'CONTRACT_SHA256.json',{'CONTRACT.json':sha(O/'CONTRACT.json')});print('CONTRACT FROZEN',len(FEATURES),flush=True)
def extract():
 d=json.loads((O/'CONTRACT.json').read_text());assert sha(O/'CONTRACT.json')==json.loads((O/'CONTRACT_SHA256.json').read_text())['CONTRACT.json'];assert not (O/'PROCESS_FEATURES.parquet').exists()
 for n,h in d['source_sha256'].items():assert sha(R/n)==h,n
 s=pd.read_parquet(S,columns=['hop','population','account_id','strong_group','fold']);s=s[(s.hop==3)&(s.population=='A_PRIMARY')].sort_values('account_id');obs=pd.read_parquet(M/'OBSERVED_CYCLE_TX_PER_ACCOUNT.parquet');status=pd.read_parquet(M/'SEARCH_STATUS.parquet');mh=pd.read_parquet(M/'MULTIHOP_FEATURES.parquet');z=s.merge(obs,on='account_id',validate='one_to_one').merge(status[['account_id','search_complete']],on='account_id',validate='one_to_one').merge(mh[['account_id']+[f'mh_h{h}_count_lower' for h in range(2,8)]],on='account_id',validate='one_to_one');assert len(z)==565
 ids=sorted({int(t) for a in z.observed_cycle_txids for t in a});db=duckdb.connect();db.execute('SET threads=2');db.register('ids',pd.DataFrame({'txid':ids}));raw=db.execute('SELECT txid,minute,source,target,paid,pcurrency,received,rcurrency FROM read_parquet(?) JOIN ids USING(txid)',[str(TX)]).df();assert len(raw)==len(ids) and raw.txid.is_unique;ledger={int(e['txid']):e for e in raw.to_dict('records')};own=pd.read_csv(OWN,dtype=str,usecols=['Bank ID','Account Number','Entity ID']);own['account_id']=own['Bank ID'].astype(int).astype(str)+':'+own['Account Number'];owners=dict(zip(own.account_id,own['Entity ID'].fillna('')))
 records=[];witness=[];audit=[];start=time.monotonic()
 for row in z.itertuples(index=False):
  raw_events=[ledger[int(t)] for t in row.observed_cycle_txids];paths,steps,stopped=enum_paths(row.account_id,raw_events);complete=bool(row.search_complete) and not stopped
  if complete:
   for h in range(2,8):assert sum(len(p)==h for p in paths)==getattr(row,f'mh_h{h}_count_lower'),(row.account_id,h)
  values=calculate(row.account_id,paths,complete,owners);records.append({'account_id':row.account_id,**values});audit.append({'account_id':row.account_id,'original_search_complete':bool(row.search_complete),'new_search_complete':not stopped,'steps':steps,'path_count':len(paths),'input_tx':len(raw_events)})
  for p in paths:
   witness.append({'account_id':row.account_id,'hop':len(p),'txids':[int(e['txid']) for e in p],'accounts':[e['source'] for e in p],'minutes':[str(e['minute']) for e in p],'variant':json.dumps(variant(p,row.account_id,owners)),'start_minute':str(p[0]['minute']),'end_minute':str(p[-1]['minute'])})
 f=pd.DataFrame(records);assert list(f.columns)==['account_id']+FEATURES and len(f)==565 and not f.account_id.duplicated().any();f.to_parquet(O/'PROCESS_FEATURES.parquet',index=False);pd.DataFrame(witness).to_parquet(O/'PATH_WITNESSES.parquet',index=False);pd.DataFrame(audit).to_parquet(O/'SEARCH_AUDIT.parquet',index=False)
 # Fold sharing among source-observed path TX and 3-hop local witness, no labels needed.
 folds=dict(zip(s.account_id,s.fold));txfold=defaultdict(set);src=defaultdict(set)
 for row in z.itertuples(index=False):
  for tid in row.observed_cycle_txids:txfold[int(tid)].add(int(row.fold));src[int(tid)].add('MULTIHOP_PATH')
 ex=pd.read_parquet(P/'EXECUTION_WITNESSES.parquet')
 for row in ex.itertuples(index=False):
  for tid in row.local_unique_physical_txids:txfold[int(tid)].add(int(folds[row.account_id]));src[int(tid)].add('3HOP_LOCAL')
 cross=[tid for tid,fold in txfold.items() if len(fold)>1];save(O/'FOLD_DEPENDENCY.json',{'known_combined_tx':len(txfold),'crossfold_tx_count':len(cross),'crossfold_txids':sorted(cross),'scope':'saved root cycle-path union plus existing 3-hop local witness; incomplete search and GFP/Context indirect lineage remain unknown'})
 summary={'accounts':len(f),'features':len(FEATURES),'source_search_incomplete':int((~z.search_complete).sum()),'new_search_capped':sum(a['new_search_complete']==False for a in audit),'complete':int(f.cyx_search_complete.sum()),'observed_path_references':len(witness),'distinct_physical_paths':len({tuple(x['txids']) for x in witness}),'known_combined_tx_crossfold':len(cross),'fraction_features_remain_null_when_unavailable':True,'labels_read':False,'api_calls':0,'seconds':round(time.monotonic()-start,2)};save(O/'EVIDENCE_SUMMARY.json',summary);names=['CONTRACT.json','PROCESS_FEATURES.parquet','PATH_WITNESSES.parquet','SEARCH_AUDIT.parquet','FOLD_DEPENDENCY.json','EVIDENCE_SUMMARY.json'];save(O/'PRETRAIN_SHA256.json',{n:sha(O/n) for n in names});print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':
 if sys.argv[1:]==['--freeze']:freeze()
 elif sys.argv[1:]==['--extract']:extract()
 else:raise SystemExit('use --freeze or --extract')
