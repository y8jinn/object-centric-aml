#!/usr/bin/env python3
"""Apply frozen documented-CYCLE labels, sensitivity cohorts, group splits."""
import hashlib,json
from pathlib import Path
import duckdb,numpy as np,pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
R=Path(__file__).resolve().parents[1];P=R/'outputs/amlworld_cycle_documented_context_protocol_v1';V=R/'outputs/amlworld_cycle_pattern_truth_audit_v2';H=R/'outputs/amlworld_cycle_pattern_evaluation_report_v1';F=R/'outputs/amlworld_cycle_documented_generalized_context_v1';O=R/'outputs/amlworld_cycle_documented_population_v1';GRAPH=R/'outputs/amlworld_account_event_ocel_v1/full/transaction_edges.parquet';TX=R/'outputs/amlworld_evaluation_truth_v1/transaction_truth.parquet'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def verify(d):
 for fn,h in json.loads((d/'SHA256.json').read_text()).items():assert sha(d/fn)==h,(d,fn)
def main():
 assert not O.exists();assert sha(P/'CONTRACT.json')==json.loads((P/'CONTRACT_SHA256.json').read_text())['CONTRACT.json']
 for d in (V,H,F):verify(d)
 a=pd.read_parquet(V/'CANDIDATE_PATTERN_TRUTH.parquet');groups=pd.read_parquet(H/'STRONG_GROUPS.parquet');a=a.merge(groups,on=['hop','account_id'],validate='one_to_one');a['excluded']=a.partial_cycle_block;a['label']=np.where(a.listed_complete_cycle_positive,1,0)
 candidates=a[['account_id']].drop_duplicates();db=duckdb.connect();db.execute('SET threads=2');db.register('candidates',candidates)
 q=db.execute("""WITH pos AS (SELECT t.source,t.target FROM read_parquet(?) t JOIN read_parquet(?) y USING(txid) WHERE y.is_laundering=1 AND t.minute>=TIMESTAMP '2022-09-02' AND t.minute<TIMESTAMP '2022-09-18 16:19') SELECT c.account_id FROM pos JOIN candidates c ON c.account_id=pos.source UNION SELECT c.account_id FROM pos JOIN candidates c ON c.account_id=pos.target""",[str(GRAPH),str(TX)]).df();flagged=set(q.account_id)
 pat=pd.read_parquet(V/'PATTERN_TX_MATCHES.parquet');other=pat[(pat.pattern_type!='CYCLE')&(pat.minute>=pd.Timestamp('2022-09-02'))&(pat.minute<pd.Timestamp('2022-09-18 16:19'))&(pat.match_status=='EXACT_UNIQUE')];other_accounts=set(other.source)|set(other.target)
 a['any_laundering_tx']=a.account_id.isin(flagged);a['other_documented_typology']=a.account_id.isin(other_accounts)
 info=pd.read_parquet(V/'CYCLE_PATTERN_BLOCKS.parquet');full_ids=set(info.loc[info.exact_unique&info.simple_cycle&info.fully_in_target_window,'pattern_id']);cy=pat[pat.pattern_id.isin(full_ids)&pat.pattern_type.eq('CYCLE')];samehop={}
 for h in (2,3,5):
  ids=set(info.loc[info.pattern_id.isin(full_ids)&info.tx_count.eq(h),'pattern_id']);z=cy[cy.pattern_id.isin(ids)];samehop[h]=set(z.source)|set(z.target)
 a['same_hop_documented_cycle']=[x in samehop[h] for x,h in zip(a.account_id,a.hop)];a['other_hop_only']=a.label.eq(1)&~a.same_hop_documented_cycle
 feat=pd.read_parquet(F/'CONTEXT.parquet');assert set(map(tuple,a[['hop','account_id']].to_numpy()))==set(map(tuple,feat[['hop','account_id']].to_numpy()))
 populations=[];splits=[];summaries=[]
 for hop in (5,3,2):
  allh=a[a.hop==hop].copy();eligible=allh[~allh.excluded].copy()
  for name in ('A_PRIMARY','B_CLEAN_NEGATIVE','C_OTHER_TYPOLOGY'):
   if name=='A_PRIMARY':sel=eligible
   elif name=='B_CLEAN_NEGATIVE':sel=eligible[(eligible.label==1)|~eligible.any_laundering_tx]
   else:sel=eligible[(eligible.label==1)|eligible.other_documented_typology]
   sel=sel.sort_values('account_id').copy();assert not sel.duplicated('account_id').any();sel['population']=name;populations.append(sel)
   yy=sel.label.to_numpy(int);gg=sel.strong_group.to_numpy();gs=sel.groupby('strong_group').agg(n=('label','size'),p=('label','sum'));gs['neg']=gs.n-gs.p
   trials=[];chosen=None
   if len(set(yy))==2:
    for k in (5,4,3,2):
     if len(gs)<k:continue
     cv=StratifiedGroupKFold(n_splits=k,shuffle=True,random_state=20260807);test=list(cv.split(np.zeros(len(yy)),yy,gg));counts=[]
     for i,(tr,va) in enumerate(test,1):
      assert not set(gg[tr])&set(gg[va]);counts.append({'fold':i,'train_positive':int(yy[tr].sum()),'train_negative':int(len(tr)-yy[tr].sum()),'valid_positive':int(yy[va].sum()),'valid_negative':int(len(va)-yy[va].sum())})
     feasible=all(min(c['train_positive'],c['train_negative'],c['valid_positive'],c['valid_negative'])>0 for c in counts);trials.append({'folds':k,'valid':feasible,'counts':counts})
     if feasible:
      chosen=k;fold=np.zeros(len(sel),int)
      for i,(_,va) in enumerate(test,1):fold[va]=i
      assert (fold>0).all();splits.append(pd.DataFrame({'hop':hop,'population':name,'account_id':sel.account_id.to_numpy(),'label':yy,'strong_group':gg,'fold':fold}));break
   rec={'hop':hop,'population':name,'all_candidate_accounts':len(allh),'excluded':int(allh.excluded.sum()),'accounts':len(sel),'positive':int(yy.sum()),'negative':int(len(yy)-yy.sum()),'prevalence':float(yy.mean()) if len(yy) else None,'samehop_positive':int(((sel.label==1)&sel.same_hop_documented_cycle).sum()),'otherhop_only_positive':int(((sel.label==1)&sel.other_hop_only).sum()),'negative_with_any_laundering_tx':int(((sel.label==0)&sel.any_laundering_tx).sum()),'negative_with_other_documented_typology':int(((sel.label==0)&sel.other_documented_typology).sum()),'groups':len(gs),'positive_groups':int(gs.p.gt(0).sum()),'negative_groups':int(gs.neg.gt(0).sum()),'largest_group':int(gs.n.max()) if len(gs) else 0,'selected_folds':chosen,'trials':trials}
   summaries.append(rec);print(json.dumps(rec,ensure_ascii=False),flush=True)
 O.mkdir(mode=0o700);pd.concat(populations).to_parquet(O/'POPULATIONS.parquet',index=False)
 if splits:pd.concat(splits).to_parquet(O/'SPLITS.parquet',index=False)
 (O/'SUMMARY.json').write_text(json.dumps({'contract_sha256':sha(P/'CONTRACT.json'),'definition':'No participation in a documented injected CYCLE pattern within the evaluation window','not_a_normality_label':True,'prior_unknown_reclassified':'listing-scope negative, not complete-crime negative','results':summaries,'models_trained':0,'api_calls':0},indent=2)+'\n')
 (O/'SHA256.json').write_text(json.dumps({p.name:sha(p) for p in sorted(O.iterdir()) if p.is_file()},indent=2)+'\n')
if __name__=='__main__':main()
