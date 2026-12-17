#!/usr/bin/env python3
"""Frozen OOF ranking of exactly matched documented FAN-IN centers; no fitting."""
import hashlib,json,time
from collections import Counter,defaultdict
from pathlib import Path
import duckdb,numpy as np,pandas as pd
from sklearn.metrics import average_precision_score
R=Path(__file__).resolve().parents[1];OUT=R/'outputs/amlworld_fanin_documented_pattern_rank_audit_v2';PLAN=R/'outputs/amlworld_fanin_pattern_rank_contract_v2';P=R/'outputs/amlworld_cycle_pattern_truth_audit_v2';D=R/'outputs/amlworld_ocpm_rich_v3_development_results_v1';BASE=R/'outputs/amlworld_phase3_first_paired_v1';GRAPH=R/'outputs/amlworld_account_event_ocel_v1/full/transaction_edges.parquet';A=R/'data/amlworld/HI-Small_accounts.csv';START=pd.Timestamp('2022-09-02');END=pd.Timestamp('2022-09-18 16:19');KLIST=(10,100,3033)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
class DSU:
 def __init__(self,items):self.p={x:x for x in items}
 def find(self,x):
  while self.p[x]!=x:self.p[x]=self.p[self.p[x]];x=self.p[x]
  return x
 def union(self,a,b):
  a,b=self.find(a),self.find(b)
  if a!=b:self.p[max(a,b)]=min(a,b)
def main():
 assert not OUT.exists();start=time.monotonic();contract=PLAN/'CONTRACT.json';assert sha(contract)==json.loads((PLAN/'SHA256.json').read_text())['CONTRACT.json'];plan=json.loads(contract.read_text())
 sources={'patterns':P/'SHA256.json','scores':D/'OOF_SCORES.parquet','split':BASE/'split_assignment.parquet','truth':BASE/'candidate_truth.parquet'}
 for k,v in sources.items():assert sha(v)==plan['source_sha256'][k],k
 assert sha(D/'OOF_SCORES.parquet')==(D/'OOF_SCORES_SHA256.txt').read_text().strip()
 for fn,h in json.loads((P/'SHA256.json').read_text()).items():assert sha(P/fn)==h,fn
 tx=pd.read_parquet(P/'PATTERN_TX_MATCHES.parquet');tx=tx[tx.pattern_type.eq('FAN-IN')].copy();assert tx.pattern_id.nunique()==40
 blocks=[]
 for pid,z in tx.groupby('pattern_id',sort=True):
  targets=sorted(set(z.target));source=set(z.source);unique_target=len(targets)==1;center=targets[0] if unique_target else None;source.discard(center);exact=bool(z.match_status.eq('EXACT_UNIQUE').all());full=bool(((z.minute>=START)&(z.minute<END)).all());overlap=bool(((z.minute>=START)&(z.minute<END)).any());valid=unique_target and exact
  blocks.append({'pattern_id':int(pid),'center':center,'target_count':len(targets),'distinct_senders':len(source),'physical_tx':len(z),'unique_tx':int(z.txid.nunique()),'all_exact_unique':exact,'valid_fanin_center':valid,'fully_within_window':full,'partially_in_window':overlap and not full,'outside_window':not overlap,'first_minute':str(z.minute.min()),'last_minute':str(z.minute.max())})
 b=pd.DataFrame(blocks);full=b[b.valid_fanin_center&b.fully_within_window];partial=b[b.partially_in_window];positives=set(full.center.dropna());partial_only=set(partial.center.dropna())-positives;invalid=b[~b.valid_fanin_center];assert (b.physical_tx==b.unique_tx).all()
 scores=pd.read_parquet(D/'OOF_SCORES.parquet');assert len(scores)==60663 and not scores.account_id.duplicated().any();assert scores[list(plan['models'])].notna().all().all()
 cand=pd.read_parquet(BASE/'candidates.parquet');cand=cand[cand.typology.eq('fan_in')];assert len(cand)==60663;assert set(cand.candidate_id)==set(scores.candidate_id)
 folds=pd.read_parquet(BASE/'split_assignment.parquet');folds=folds[folds.typology.eq('fan_in')];folds=folds[['candidate_id','validation_fold','owner_entity_id','group_id']];scores=scores.merge(folds,on='candidate_id',validate='one_to_one',suffixes=('','_expected'));assert (scores.validation_fold==scores.validation_fold_expected).all()
 truth=pd.read_parquet(BASE/'candidate_truth.parquet');scores=scores.merge(truth,on='candidate_id',validate='one_to_one');assert int(scores.label.sum())==1865
 base_summary=json.loads((D/'SUMMARY.json').read_text())['metrics']['PRIMARY']
 for col,model in [('PRIMARY_GFP','GFP'),('PRIMARY_M0','M0'),('PRIMARY_M3_rich','M3_rich')]:assert abs(average_precision_score(scores.label,scores[col])-base_summary[model]['AP'])<1e-12
 universe=set(scores.account_id);included=positives&universe;missing=positives-universe;unknown=partial_only&universe
 scores['documented_fanin_positive']=scores.account_id.isin(included);scores['partial_only_unknown']=scores.account_id.isin(unknown);scores['listed_scope_label']=scores.documented_fanin_positive.astype(int)
 groups=DSU(positives)
 own=pd.read_csv(A,usecols=['Bank ID','Account Number','Entity ID'],dtype=str);own['account_id']=own['Bank ID'].map(lambda s:s.lstrip('0') or '0')+':'+own['Account Number'];assert not own.account_id.duplicated().any();own=own.set_index('account_id')['Entity ID'];assert all(a in own for a in positives)
 for _,z in pd.DataFrame({'center':sorted(positives),'owner':[own[x] for x in sorted(positives)]}).groupby('owner'):
  xs=z.center.tolist()
  for x in xs[1:]:groups.union(xs[0],x)
 senders=defaultdict(set)
 for b0 in full.itertuples():
  for sender in set(tx.loc[tx.pattern_id.eq(b0.pattern_id),'source'])-{b0.center}:senders[sender].add(b0.center)
 for cs in senders.values():
  xs=sorted(cs)
  for x in xs[1:]:groups.union(xs[0],x)
 db=duckdb.connect();db.execute('SET threads=2');db.register('centers',pd.DataFrame({'account_id':sorted(positives)}));inter=db.execute("""SELECT DISTINCT t.source,t.target,t.txid FROM read_parquet(?) t JOIN centers a ON t.source=a.account_id JOIN centers b ON t.target=b.account_id WHERE t.source<>t.target AND t.minute>=? AND t.minute<?""",[str(GRAPH),START,END]).df()
 for x in inter.itertuples():groups.union(x.source,x.target)
 positive_groups={x:groups.find(x) for x in positives};included_groups={positive_groups[x] for x in included};covered_groups={positive_groups[x] for x in included};
 scores['strong_pattern_group']=scores.account_id.map(positive_groups)
 model_metrics={};selected={};ranked={}
 eligible_mask=~scores.partial_only_unknown
 for col in plan['models']:
  z=scores.sort_values([col,'account_id'],ascending=[False,True],kind='mergesort').copy();z['rank']=np.arange(1,len(z)+1);ranked[col]=z.set_index('account_id')['rank'];selected[col]=set(z.head(3033).account_id);hits={str(k):{'documented_positive_centers':int(z.head(k).documented_fanin_positive.sum()),'documented_yield':float(z.head(k).documented_fanin_positive.sum()/k),'recall_of_eligible_documented_centers':float(z.head(k).documented_fanin_positive.sum()/len(included)) if included else None,'partial_only_unknown_in_top':int(z.head(k).partial_only_unknown.sum())} for k in KLIST}
  s=z[z.documented_fanin_positive];proxy=z[~z.partial_only_unknown];model_metrics[col]={'top_k':hits,'median_rank':float(s['rank'].median()) if len(s) else None,'mean_rank':float(s['rank'].mean()) if len(s) else None,'min_rank':int(s['rank'].min()) if len(s) else None,'max_rank':int(s['rank'].max()) if len(s) else None,'listed_scope_AP_nonlisted_proxy_not_crime_classification':float(average_precision_score(proxy.listed_scope_label,proxy[col])) if included else None,'listed_scope_evaluation_accounts':len(proxy)}
 center_rows=[]
 for a in sorted(positives):
  related=full[full.center.eq(a)];row={'account_id':a,'eligible_candidate':a in universe,'documented_pattern_ids':related.pattern_id.astype(int).tolist(),'full_pattern_count':len(related),'owner_entity_id':own[a],'strong_pattern_group':positive_groups[a]}
  for col in plan['models']:row[col+'_rank']=int(ranked[col][a]) if a in universe else None
  center_rows.append(row)
 center=pd.DataFrame(center_rows); comparisons={}
 for before,after in [('PRIMARY_GFP','PRIMARY_M0'),('PRIMARY_M0','PRIMARY_M3_rich'),('PRIMARY_GFP','PRIMARY_M3_rich')]:
  inc=(selected[after]-selected[before])&included;drop=(selected[before]-selected[after])&included;comparisons[f'{after}_minus_{before}']={'new_documented_centers':len(inc),'lost_documented_centers':len(drop),'net_change':len(inc)-len(drop),'new_accounts':sorted(inc),'lost_accounts':sorted(drop)}
 # Independent groups among candidate centers do not imply scenario or indirect graph independence.
 common_sender_pairs=sum(len(v)*(len(v)-1)//2 for v in senders.values());group_sizes=Counter(positive_groups.values());foldpattern=center[center.eligible_candidate].merge(scores[['account_id','validation_fold','group_id']],on='account_id',validate='one_to_one');cross_fold=foldpattern.groupby('strong_pattern_group').validation_fold.nunique();
 result={'status':'POST_HOC_DOCUMENTED_PATTERN_RANK_AUDIT_NOT_PATTERN_TRAINING','window':[str(START),str(END)],'blocks_total':len(b),'block_valid_centers':int(b.valid_fanin_center.sum()),'full_blocks':len(full),'partial_blocks':int(b.partially_in_window.sum()),'outside_blocks':int(b.outside_window.sum()),'invalid_blocks':len(invalid),'full_blocks_tx':int(full.physical_tx.sum()),'all_fanin_tx_exact':int(tx.match_status.eq('EXACT_UNIQUE').sum()),'full_pattern_unique_centers':len(positives),'full_pattern_centers_eligible':len(included),'full_pattern_centers_outside_candidate':len(missing),'partial_only_centers_in_candidates':len(unknown),'candidate_population':len(scores),'full_centers_old_inbound_laundering_positive':int(scores[scores.documented_fanin_positive].label.sum()),'phase3_group_count_included_centers':int(scores[scores.documented_fanin_positive].group_id.nunique()),'center_owner_count':len(set(own[x] for x in positives)),'strong_pattern_groups_total':len(group_sizes),'strong_pattern_groups_with_candidate_centers':len(included_groups),'strong_group_sizes':sorted(group_sizes.values(),reverse=True),'shared_sender_center_pairs':common_sender_pairs,'direct_center_tx':len(inter),'strong_groups_spanning_original_folds':int((cross_fold>1).sum()),'models':model_metrics,'comparisons':comparisons,'original_ap_reverified':{k:base_summary[v]['AP'] for k,v in [('GFP','GFP'),('Context','M0'),('Process','M3_rich')]},'warning':'Models were originally trained on laundering-labeled inbound transactions, some from these scenarios; scores are OOF but not independent pattern holdout, shared senders/transactions and development exposure remain. Pattern-list negatives are not a complete ground truth. No causality or new model training.','elapsed_seconds':round(time.monotonic()-start,2),'model_training':False,'api_calls':0}
 OUT.mkdir(mode=0o700);b.to_parquet(OUT/'FANIN_PATTERN_BLOCKS.parquet',index=False);center.to_parquet(OUT/'FANIN_CENTER_RANKS.parquet',index=False);tx.to_parquet(OUT/'FANIN_PATTERN_PHYSICAL_TX.parquet',index=False);(OUT/'SUMMARY.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n');(OUT/'SHA256.json').write_text(json.dumps({x.name:sha(x) for x in sorted(OUT.iterdir()) if x.is_file()},indent=2)+'\n');print(json.dumps(result,indent=2,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
