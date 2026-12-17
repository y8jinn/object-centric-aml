#!/usr/bin/env python3
"""Offline evaluator-only cycle pattern reconstruction and split feasibility."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

R = Path(__file__).resolve().parents[1]
RAW = R/'data/amlworld/HI-Small_Trans.csv'
PAT = R/'data/amlworld/HI-Small_Patterns.txt'
OWN = R/'data/amlworld/HI-Small_accounts.csv'
GRAPH = R/'outputs/amlworld_account_event_ocel_v1/full/transaction_edges.parquet'
TRUTH = R/'outputs/amlworld_evaluation_truth_v1/transaction_truth.parquet'
OLD = R/'outputs/amlworld_evaluation_truth_v1/pattern_truth.parquet'
FIVE = R/'outputs/amlworld_cycle5_phase3_candidates_v1'
SHORT = R/'outputs/amlworld_shortcycles_target_candidates_v1'
OUT = R/'outputs/amlworld_cycle_pattern_truth_audit_v2'
START, END = pd.Timestamp('2022-09-02'), pd.Timestamp('2022-09-18 16:19')

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def acct(bank, num): return (bank.lstrip('0') or '0')+':'+num
def canonical(seq):
 seq=tuple(seq)
 return min(seq[i:]+seq[:i] for i in range(len(seq)))

class DSU:
 def __init__(self, nodes): self.p={x:x for x in nodes}
 def find(self,x):
  while x!=self.p[x]: self.p[x]=self.p[self.p[x]]; x=self.p[x]
  return x
 def union(self,a,b):
  a,b=self.find(a),self.find(b)
  if a!=b:self.p[max(a,b)]=min(a,b)

def main():
 assert not OUT.exists()
 for d in (FIVE,SHORT):
  for n,h in json.loads((d/'SHA256.json').read_text()).items():assert sha(d/n)==h,(d,n)
 blocks=[]; active=None; rows=[]
 with PAT.open(newline='') as f:
  for line_no,line in enumerate(f,1):
   s=line.strip()
   if not s: continue
   if s.startswith('BEGIN LAUNDERING ATTEMPT'):
    assert active is None
    active={'pattern_id':len(blocks)+1,'header':s,'rows':[]}
   elif s.startswith('END LAUNDERING ATTEMPT'):
    assert active is not None
    active['end']=s;blocks.append(active);active=None
   else:
    assert active is not None
    row=tuple(next(csv.reader([line])));assert len(row)==11
    active['rows'].append((line_no,row));rows.append((active['pattern_id'],line_no,row))
 assert active is None
 pattern_by_record=defaultdict(list)
 for pid,line,row in rows:pattern_by_record[row].append((pid,line))
 matches=defaultdict(list)
 with RAW.open(newline='') as f:
  rd=csv.reader(f); header=next(rd);assert len(header)==11 and header[-1]=='Is Laundering'
  for txid,row in enumerate(rd,2):
   key=tuple(row)
   if key in pattern_by_record:matches[key].append(txid)
 old=pd.read_parquet(OLD);oldmap={(int(r.pattern_id),int(r.pattern_file_line)):int(r.txid) for r in old.itertuples()}
 mapped=[]
 for pid,line,row in rows:
  refs=pattern_by_record[row]; txids=matches.get(row,[])
  status='EXACT_UNIQUE' if len(refs)==1 and len(txids)==1 else ('NO_MATCH' if not txids else 'AMBIGUOUS')
  txid=txids[0] if status=='EXACT_UNIQUE' else None
  if txid is not None:assert oldmap.get((pid,line))==txid
  mapped.append({'pattern_id':pid,'pattern_file_line':line,'match_status':status,'txid':txid,'source':acct(row[1],row[2]),'target':acct(row[3],row[4]),'minute':pd.to_datetime(row[0],format='%Y/%m/%d %H:%M'),'paid_amount':row[5],'paid_currency':row[6],'received_amount':row[7],'received_currency':row[8],'format':row[9],'is_laundering':int(row[10])})
 m=pd.DataFrame(mapped); m['txid']=m.txid.astype('Int64');
 types={b['pattern_id']:b['header'].split(' - ',1)[1].split(':',1)[0].strip().upper() for b in blocks}
 m['pattern_type']=m.pattern_id.map(types); cycle=m[m.pattern_type=='CYCLE'].copy()
 block_info=[]
 for b in blocks:
  if types[b['pattern_id']]!='CYCLE':continue
  z=cycle[cycle.pattern_id==b['pattern_id']].sort_values('pattern_file_line')
  sources=z.source.tolist();targets=z.target.tolist()
  closed=bool(len(z)>=2 and all(targets[i]==sources[(i+1)%len(z)] for i in range(len(z))))
  simple=bool(closed and len(set(sources))==len(sources))
  fully=bool(((z.minute>=START)&(z.minute<END)).all())
  overlaps=bool(((z.minute>=START)&(z.minute<END)).any())
  block_info.append({'pattern_id':b['pattern_id'],'tx_count':len(z),'unique_accounts':len(set(sources)|set(targets)),'exact_unique':bool((z.match_status=='EXACT_UNIQUE').all()),'closed_sequence':closed,'simple_cycle':simple,'fully_in_target_window':fully,'overlaps_target_window':overlaps,'first_minute':str(z.minute.min()),'last_minute':str(z.minute.max()),'canonical':canonical(sources) if simple else None})
 binfo=pd.DataFrame(block_info)
 fully_ids=set(binfo.loc[binfo.exact_unique & binfo.simple_cycle & binfo.fully_in_target_window,'pattern_id'])
 partial_ids=set(binfo.loc[binfo.overlaps_target_window & ~binfo.pattern_id.isin(fully_ids),'pattern_id'])
 fullcycle=cycle[cycle.pattern_id.isin(fully_ids)]
 positive=set(fullcycle.source)|set(fullcycle.target)
 gfp=pd.read_parquet(R/'outputs/amlworld_gfp_account_safe_v1/account_gfp.parquet');gcols=[x for x in gfp if x.startswith(('out_mean__','out_max__','in_mean__','in_max__'))];assert len(gcols)==860
 context=pd.read_parquet(R/'outputs/amlworld_cycle5_minute_context11_v1/CONTEXT11.parquet')
 partial=cycle[cycle.pattern_id.isin(partial_ids)]; partial_accounts=set(partial.source)|set(partial.target)
 owners=pd.read_csv(OWN,usecols=['Bank ID','Account Number','Entity ID'],dtype=str);owners['account_id']=[acct(a,b) for a,b in zip(owners['Bank ID'],owners['Account Number'])];assert not owners.account_id.duplicated().any();own=owners.set_index('account_id')['Entity ID']
 db=duckdb.connect();db.execute('SET threads=2');db.register('matched',m.loc[m.match_status=='EXACT_UNIQUE',['txid']].astype({'txid':'int64'}))
 global_truth=db.execute("""SELECT count(*) total, sum(CASE WHEN x.is_laundering=1 THEN 1 ELSE 0 END) pos,
 sum(CASE WHEN x.is_laundering=1 AND m.txid IS NOT NULL THEN 1 ELSE 0 END) pos_matched,
 sum(CASE WHEN x.is_laundering=1 AND m.txid IS NULL THEN 1 ELSE 0 END) pos_unlisted
 FROM read_parquet(?) t JOIN read_parquet(?) x USING(txid) LEFT JOIN matched m USING(txid)
 WHERE t.minute >= ? AND t.minute < ?""",[str(GRAPH),str(TRUTH),START,END]).fetchdf().iloc[0].to_dict()
 all_info=[]; candidate_out=[]; split_out=[]; route_out=[]
 cycle_canon=defaultdict(list)
 for x in binfo.itertuples():
  if x.pattern_id in fully_ids and x.canonical is not None:cycle_canon[tuple(x.canonical)].append(int(x.pattern_id))
 for hop in (5,3,2):
  if hop==5:
   routes=pd.read_parquet(FIVE/'ROUTES.parquet');members=pd.read_parquet(FIVE/'ROUTE_MEMBERS.parquet');edges=pd.read_parquet(FIVE/'ROUTE_EDGES.parquet')
   prev=pd.read_parquet(R/'outputs/amlworld_cycle5_phase3_group_audit_v1/ACCOUNT_TRUTH.parquet')
  else:
   routes=pd.read_parquet(SHORT/'ROUTES.parquet');routes=routes[routes.hop==hop].copy()
   ids=set(routes.route_id);members=pd.read_parquet(SHORT/'MEMBERS.parquet');members=members[members.route_id.isin(ids)].copy();edges=pd.read_parquet(SHORT/'EDGES.parquet');edges=edges[edges.route_id.isin(ids)].copy()
   oldr=pd.read_parquet(R/'outputs/amlworld_shortcycles_target_group_feasibility_v1/ROUTE_LABELS.parquet');oldr=oldr[oldr.hop==hop][['route_id','label']]
   prev=members.merge(oldr,on='route_id',validate='many_to_one').groupby('account_id',as_index=False).label.max()
  nodes=set(members.account_id); assert all(x in own for x in nodes)
  ds=DSU(nodes)
  for _,z in members.groupby('route_id',sort=False):
   vals=z.account_id.tolist()
   for q in vals[1:]:ds.union(vals[0],q)
  for _,z in pd.DataFrame({'account_id':sorted(nodes),'owner':[own[x] for x in sorted(nodes)]}).groupby('owner',sort=False):
   vals=z.account_id.tolist()
   for q in vals[1:]:ds.union(vals[0],q)
  candidates=pd.DataFrame({'account_id':sorted(nodes)})
  candidates['group_id']=candidates.account_id.map(ds.find)
  candidates['listed_complete_cycle_positive']=candidates.account_id.isin(positive)
  candidates['partial_cycle_block']=candidates.account_id.isin(partial_accounts)
  candidates['ground_truth']=np.where(candidates.listed_complete_cycle_positive,'POSITIVE','UNKNOWN')
  candidates['listed_scope_nonparticipant']=~candidates.listed_complete_cycle_positive
  candidates=candidates.merge(prev,on='account_id',how='left',validate='one_to_one');assert candidates.label.notna().all()
  candidates.rename(columns={'label':'old_is_laundering_route_proxy'},inplace=True);candidates['hop']=hop
  z=routes.copy();z['canonical']=z.route.map(lambda a:canonical(tuple(a)));z['matched_fully_observed_cycle_pattern_ids']=z.canonical.map(lambda a:','.join(str(x) for x in cycle_canon.get(a,[])));z['exact_pattern_route']=z.matched_fully_observed_cycle_pattern_ids.ne('');z['hop']=hop
  num_pos=int(candidates.listed_complete_cycle_positive.sum());num_listed=int(candidates.listed_scope_nonparticipant.sum())
  gs=candidates.groupby('group_id').agg(n=('account_id','size'),p=('listed_complete_cycle_positive','sum'));gs['nonlisted']=gs.n-gs.p
  same_hop_ids={x.pattern_id for x in binfo.itertuples() if x.pattern_id in fully_ids and x.tx_count==hop}
  samehop=fullcycle[fullcycle.pattern_id.isin(same_hop_ids)];samehop_accounts=set(samehop.source)|set(samehop.target)
  seen_pattern_ids=set(int(x) for text in z.matched_fully_observed_cycle_pattern_ids if text for x in text.split(','))
  db.register('candidate_groups',candidates[['account_id','group_id']]);db.register('route_edges_current',edges)
  cross=db.execute("""SELECT count(DISTINCT t.txid) FROM read_parquet(?) t
    JOIN candidate_groups a ON t.source=a.account_id JOIN candidate_groups b ON t.target=b.account_id
    WHERE a.group_id<>b.group_id AND t.minute>=? AND t.minute<?""",[str(GRAPH),START,END]).fetchone()[0]
  db.register('matched_types',m.loc[m.match_status=='EXACT_UNIQUE',['txid','pattern_type']].astype({'txid':'int64'}))
  tx_types=db.execute("""SELECT coalesce(p.pattern_type,'UNLISTED') typ,count(DISTINCT t.txid) n
   FROM route_edges_current e JOIN read_parquet(?) t ON t.source=e.source AND t.target=e.target
   JOIN read_parquet(?) y USING(txid) LEFT JOIN matched_types p USING(txid)
   WHERE y.is_laundering=1 AND t.minute>=? AND t.minute<? GROUP BY 1 ORDER BY 1""",[str(GRAPH),str(TRUTH),START,END]).fetchall()
  gf=candidates[['account_id']].merge(gfp[['account_id']+gcols],on='account_id',validate='one_to_one');assert len(gf)==len(candidates)
  variation={'gfp_columns':len(gcols),'gfp_varying_nonnull_columns':int(sum(gf[x].nunique(dropna=True)>1 for x in gcols)),'gfp_all_missing_columns':int(sum(gf[x].notna().sum()==0 for x in gcols))}
  if hop==5:
   cf=candidates[['account_id']].merge(context,on='account_id',validate='one_to_one');cc=[x for x in cf if x!='account_id'];variation.update(context_columns=len(cc),context_varying_columns=int(sum(cf[x].nunique(dropna=True)>1 for x in cc)),context_all_missing_columns=int(sum(cf[x].notna().sum()==0 for x in cc)))
  else:variation['context_note']='Original 5-hop Context11 not computed for this cohort.'
  # A split using listed nonparticipants as negatives is only a hypothetical sensitivity diagnostic.
  folds=[]
  if len(gs)>=5 and gs.p.gt(0).sum()>=5 and gs.nonlisted.gt(0).sum()>=5:
   yy=candidates.listed_complete_cycle_positive.astype(int).to_numpy();gg=candidates.group_id.to_numpy()
   for i,(tr,va) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=20260807).split(np.zeros(len(yy)),yy,gg),1):
    assert not set(gg[tr])&set(gg[va]);folds.append({'fold':i,'train_pos':int(yy[tr].sum()),'train_nonlisted':int(len(tr)-yy[tr].sum()),'valid_pos':int(yy[va].sum()),'valid_nonlisted':int(len(va)-yy[va].sum())})
  n_pattern_all=sum(1 for x in binfo.itertuples() if x.pattern_id in fully_ids and x.tx_count==hop)
  rec={'hop':hop,'routes':len(routes),'accounts':len(candidates),'pattern_positive_accounts':num_pos,'certified_negative_accounts':0,'unknown_accounts':len(candidates)-num_pos,'listed_nonparticipants_unverified_as_negative':num_listed,'partial_cycle_block_accounts':int(candidates.partial_cycle_block.sum()),'complete_cycle_positive_accounts_in_same_hop':len(samehop_accounts&nodes),'all_complete_cycle_positive_accounts':len(positive),'candidate_account_coverage_of_all_complete_cycle_participants':len(positive&nodes)/len(positive) if positive else None,'same_hop_pattern_participants':len(samehop_accounts),'same_hop_participants_covered':len(samehop_accounts&nodes),'fully_observed_simple_injected_patterns_same_hop':n_pattern_all,'exact_pattern_routes':int(z.exact_pattern_route.sum()),'pattern_blocks_with_exact_candidate_route':len(seen_pattern_ids),'old_proxy_positive':int(candidates.old_is_laundering_route_proxy.sum()),'old_proxy_pos_new_pos':int(((candidates.old_is_laundering_route_proxy==1)&candidates.listed_complete_cycle_positive).sum()),'old_proxy_pos_not_verified_cycle':int(((candidates.old_is_laundering_route_proxy==1)&~candidates.listed_complete_cycle_positive).sum()),'old_proxy_neg_new_pos':int(((candidates.old_is_laundering_route_proxy==0)&candidates.listed_complete_cycle_positive).sum()),'old_positive_edge_tx_types':dict(tx_types),'route_owner_groups':len(gs),'positive_bearing_groups':int(gs.p.gt(0).sum()),'groups_with_nonlisted':int(gs.nonlisted.gt(0).sum()),'largest_group':int(gs.n.max()),'physical_direct_tx_crossing_route_owner_groups':int(cross),'feature_variation':variation,'conditional_proxy_5fold':folds,'conditional_proxy_not_valid_ground_truth':True}
  all_info.append(rec);candidate_out.append(candidates);route_out.append(z.drop(columns=['canonical']));split_out.extend([dict(hop=hop,**x) for x in folds])
  print(json.dumps({'hop':hop,**rec},ensure_ascii=False),flush=True)
 summary={'patterns_total':len(blocks),'types':dict(Counter(types.values())),'pattern_rows':len(m),'pattern_match_status':dict(Counter(m.match_status)),'cycle_blocks':len(binfo),'cycle_rows':len(cycle),'cycle_match_status':dict(Counter(cycle.match_status)),'cycle_simple_closed_blocks':int(binfo.simple_cycle.sum()),'cycle_fully_observed_exact_simple_blocks':len(fully_ids),'cycle_partially_observed_blocks':len(partial_ids),'cycle_complete_participants':len(positive),'cycle_hop_distribution_all':dict(Counter(str(x) for x in binfo.tx_count)),'cycle_hop_distribution_complete':dict(Counter(str(x.tx_count) for x in binfo.itertuples() if x.pattern_id in fully_ids)),'target_transaction_truth_coverage':{k:int(v) for k,v in global_truth.items()},'ground_truth_warning':'Pattern list completeness is not independently established; unmatched positive transactions exist. Nonparticipants in listed complete cycles are UNKNOWN for global cycle membership, not certified negatives.','hop_results':all_info,'training':False,'api_calls':0}
 OUT.mkdir(mode=0o700)
 m.to_parquet(OUT/'PATTERN_TX_MATCHES.parquet',index=False);binfo.drop(columns=['canonical']).to_parquet(OUT/'CYCLE_PATTERN_BLOCKS.parquet',index=False);pd.concat(candidate_out).to_parquet(OUT/'CANDIDATE_PATTERN_TRUTH.parquet',index=False);pd.concat(route_out).to_parquet(OUT/'ROUTE_PATTERN_MATCH.parquet',index=False)
 (OUT/'SUMMARY.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,default=str)+'\n')
 inputs=[RAW,PAT,OWN,GRAPH,TRUTH,OLD,FIVE/'SHA256.json',SHORT/'SHA256.json',Path(__file__)]
 (OUT/'INPUT_SHA256.json').write_text(json.dumps({str(p.relative_to(R)):sha(p) for p in inputs},indent=2)+'\n')
 (OUT/'SHA256.json').write_text(json.dumps({p.name:sha(p) for p in sorted(OUT.iterdir()) if p.is_file()},indent=2)+'\n')
 print(json.dumps(summary,ensure_ascii=False,indent=2,default=str),flush=True)

if __name__=='__main__':main()
