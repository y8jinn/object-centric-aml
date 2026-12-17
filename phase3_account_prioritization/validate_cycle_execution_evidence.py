#!/usr/bin/env python3
"""Independent ledger and per-feature check of label-blind Cycle execution evidence."""
import hashlib,json
from collections import defaultdict
from pathlib import Path
import duckdb,numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'outputs/amlworld_cycle_crosslength_process_development_v1';TX=R/'outputs/amlworld_account_event_ocel_v1/full/transaction_edges.parquet';OWN=R/'data/amlworld/HI-Small_accounts.csv';M=R/'outputs/amlworld_cycle_multihop_2to7_recovery_development_v1';S=R/'outputs/amlworld_cycle_documented_population_v1/SPLITS.parquet'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def disjoint(intervals):
 n=0;end=None
 for a,b in sorted(intervals,key=lambda x:(x[1],x[0])):
  if end is None or a>end:n+=1;end=b
 return n
def main():
 assert not (O/'VALIDATION.json').exists()
 for n,h in json.loads((O/'PRETRAIN_SHA256.json').read_text()).items():assert sha(O/n)==h,n
 f=pd.read_parquet(O/'PROCESS_FEATURES.parquet').set_index('account_id');w=pd.read_parquet(O/'PATH_WITNESSES.parquet');audit=pd.read_parquet(O/'SEARCH_AUDIT.parquet').set_index('account_id');scope=pd.read_parquet(M/'OBSERVED_CYCLE_TX_PER_ACCOUNT.parquet').set_index('account_id');ids=sorted({int(i) for seq in w.txids for i in seq});db=duckdb.connect();db.execute('SET threads=2');db.register('ids',pd.DataFrame({'txid':ids}));raw=db.execute('SELECT txid,minute,source,target,paid,pcurrency,received,rcurrency FROM read_parquet(?) JOIN ids USING(txid)',[str(TX)]).df();ledger={int(x.txid):x for x in raw.itertuples(index=False)};assert len(ledger)==len(ids)
 own=pd.read_csv(OWN,dtype=str,usecols=['Bank ID','Account Number','Entity ID']);own['account_id']=own['Bank ID'].astype(int).astype(str)+':'+own['Account Number'];owners=dict(zip(own.account_id,own['Entity ID'].fillna('')));byacc={a:list(g.itertuples(index=False)) for a,g in w.groupby('account_id',sort=False)};allchecks=[];path_count=0
 for account,row in f.iterrows():
  records=byacc.get(account,[]);complete=bool(audit.loc[account,'original_search_complete']) and bool(audit.loc[account,'new_search_complete']);allowed=set(map(int,scope.loc[account,'observed_cycle_txids']));paths=[];seen=set();root_sr={};root_rs={};peer={};partners=set();txs=set();groups=defaultdict(list);owners_known=True;span=[]
  for x in records:
   ids0=tuple(map(int,x.txids));assert 2<=len(ids0)<=7 and ids0 not in seen and set(ids0)<=allowed;seen.add(ids0);es=[ledger[i] for i in ids0];assert all(es[i].minute<es[i+1].minute and es[i].target==es[i+1].source for i in range(len(es)-1)) and es[-1].target==es[0].source;accts=[z.source for z in es];assert len(accts)==len(set(accts)) and account in accts and accts==list(x.accounts) and len(ids0)==x.hop;assert [str(z.minute) for z in es]==list(x.minutes);partners.update(set(accts)-{account});txs.update(ids0);interval=(es[0].minute,es[-1].minute);paths.append(interval);span.append((es[-1].minute-es[0].minute).total_seconds()/60/len(es));owner_ids=[owners.get(a,'') for a in accts]
   if all(owner_ids):
    seenowners={};canon=[]
    for e in owner_ids:
     if e not in seenowners:seenowners[e]=len(seenowners)
     canon.append(seenowners[e])
    v=(len(es),accts.index(account),tuple(canon));groups[v].append(interval);assert json.loads(x.variant)==[v[0],v[1],list(v[2])]
   else:owners_known=False;assert json.loads(x.variant) is None
   for a in accts:
    tx=[e for e in es if a in (e.source,e.target)];assert len(tx)==2;first,second=tx;typ=('S' if first.source==a else 'R')+('S' if second.source==a else 'R');assert typ in ('SR','RS');key=(a,int(first.txid),int(second.txid));rec=((second.minute-first.minute).total_seconds()/60,first,second)
    if a==account:(root_sr if typ=='SR' else root_rs)[key]=rec
    elif typ=='RS':peer[key]=rec
   path_count+=1
  powners=[owners.get(a,'') for a in partners];po_ok=all(powners);no=len(set(powners)) if po_ok else None;comparable=[(a,b) for lag,a,b in peer.values() if a.rcurrency==b.pcurrency and a.received>0 and b.paid>0];ratios=[min(a.received,b.paid)/max(a.received,b.paid) for a,b in comparable];med=lambda v:float(np.median(v)) if complete and v else None;nwin=disjoint(paths);paircount=len(root_sr)+len(root_rs)
  expected={'cyx_search_complete':int(complete),'cyx_observed_path_count_lower':len(records),'cyx_unique_cycle_tx_count_lower':len(txs),'cyx_counterparty_account_count_lower':len(partners),'cyx_counterparty_entity_count_lower':no,'cyx_counterparty_entities_per_account':no/len(partners) if complete and po_ok and partners else None,'cyx_distinct_length_count_lower':len({x.hop for x in records}),'cyx_focal_SR_pair_count_lower':len(root_sr),'cyx_focal_RS_pair_count_lower':len(root_rs),'cyx_focal_SR_pair_fraction':len(root_sr)/paircount if complete and paircount else None,'cyx_focal_SR_gap_median_min':med([v[0] for v in root_sr.values()]),'cyx_focal_RS_gap_median_min':med([v[0] for v in root_rs.values()]),'cyx_peer_RS_pair_count_lower':len(peer),'cyx_peer_RS_gap_median_min':med([v[0] for v in peer.values()]),'cyx_peer_same_currency_fraction':len(comparable)/len(peer) if complete and peer else None,'cyx_peer_comparable_amount_ratio_median':med(ratios),'cyx_path_span_per_hop_median':med(span),'cyx_nonoverlap_path_windows_lower':nwin,'cyx_structural_variants_lower':len(groups) if owners_known else None,'cyx_same_variant_disjoint_windows':int(any(disjoint(v)>=2 for v in groups.values())) if complete and owners_known and nwin>=2 else None}
  for col in f.columns:
   a,b=row[col],expected[col];equal=(pd.isna(a) and b is None) or (not pd.isna(a) and b is not None and np.isclose(float(a),float(b),rtol=1e-10,atol=1e-10));allchecks.append((account,col,'MATCH' if equal else 'MISMATCH'));assert equal,(account,col,a,b)
 report={'all_checks_pass':True,'accounts':len(f),'features':len(f.columns),'feature_cells_checked':len(allchecks),'paths_checked':path_count,'unique_physical_tx_checked':len(ids),'same_minute_never_strict':True,'timestamp_direction_roles_and_currency_checked':True,'missing_scope_preserved':True,'physical_event_dedup_and_disjoint_windows_checked':True,'path_variant_not_full_neighborhood':True,'labels_read':False,'api_calls':0};(O/'VALIDATION.json').write_text(json.dumps(report,indent=2)+'\n');(O/'VALIDATION_SHA256.json').write_text(json.dumps({'VALIDATION.json':sha(O/'VALIDATION.json'),'validator':sha(Path(__file__))},indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
