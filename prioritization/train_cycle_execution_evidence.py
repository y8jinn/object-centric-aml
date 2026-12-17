#!/usr/bin/env python3
"""Frozen original-fold development comparison of cross-length Cycle evidence."""
import hashlib,json,runpy,sys,time
from pathlib import Path
import duckdb,numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
R=Path(__file__).resolve().parents[1];O=R/'outputs/amlworld_cycle_crosslength_process_development_v1';P=R/'outputs/amlworld_cycle3_fullwindow_process_v3_1_development_v1';M=R/'outputs/amlworld_cycle_multihop_2to7_recovery_development_v1';S=R/'outputs/amlworld_cycle_documented_population_v1/SPLITS.parquet';C=R/'outputs/amlworld_cycle_documented_generalized_context_v1/CONTEXT.parquet';G=R/'outputs/amlworld_gfp_account_safe_v1/account_gfp.parquet';CFG=R/'config/cycle_5hop_context_protocol_v1.json'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def main():
 assert __import__('sys').argv[1:]==['--execute'] and not (O/'RESULT.json').exists();d=json.loads((O/'CONTRACT.json').read_text());assert sha(O/'CONTRACT.json')==json.loads((O/'CONTRACT_SHA256.json').read_text())['CONTRACT.json'];assert json.loads((O/'VALIDATION.json').read_text())['all_checks_pass']
 for p,h in d['source_sha256'].items():assert sha(R/p)==h,p
 for p,h in json.loads((O/'PRETRAIN_SHA256.json').read_text()).items():assert sha(O/p)==h,p
 f=pd.read_parquet(O/'PROCESS_FEATURES.parquet');pc=d['feature_names'];assert list(f)==['account_id']+pc and len(pc)==20;v3=pd.read_parquet(P/'PROCESS_FEATURES.parquet');oldpc=json.loads((P/'CONTRACT.json').read_text())['features'];cn=json.loads(CFG.read_text())['context_features'];s=pd.read_parquet(S);s=s[(s.hop==3)&(s.population=='A_PRIMARY')].sort_values('account_id');ctx=pd.read_parquet(C);ctx=ctx[ctx.hop==3];db=duckdb.connect();db.execute('SET threads=2');db.register('s',s[['account_id']]);g=db.execute('SELECT g.* FROM read_parquet(?) g JOIN s USING(account_id)',[str(G)]).df();gc=[a for a in g if a.startswith(('out_mean__','out_max__','in_mean__','in_max__'))];assert len(gc)==860 and len(cn)==11 and len(oldpc)==58
 data=s.merge(g[['account_id']+gc],on='account_id',validate='one_to_one').merge(ctx[['account_id']+cn],on='account_id',validate='one_to_one').merge(v3,on='account_id',validate='one_to_one').merge(f,on='account_id',validate='one_to_one').sort_values('account_id').reset_index(drop=True);old=pd.read_parquet(P/'OOF_PAIRED.parquet').sort_values('account_id').reset_index(drop=True);mh=pd.read_parquet(M/'OOF_PAIRED.parquet').sort_values('account_id').reset_index(drop=True);assert len(data)==565 and data.label.sum()==40
 for k in ['account_id','label','fold','strong_group']:assert data[k].equals(old[k]) and data[k].equals(mh[k]),k
 mod=runpy.run_path(str(R/'src/evaluate_bc_detection.py'));prep=mod['features'];factory=mod['S043'].make_gfp_booster;arms={'CYCLE_NEW':cn+pc,'V3_PLUS_CYCLE_NEW':cn+oldpc+pc};y=data.label.to_numpy(int);ids=data.account_id.to_numpy(str);scores={'GFP':old.GFP.to_numpy(),'CONTEXT':old.CONTEXT.to_numpy(),'V3':old.V3_FULL.to_numpy(),'MULTIHOP':mh.MULTIHOP.to_numpy()};scores.update({k:np.full(len(data),np.nan) for k in arms});folds=[];usage=[];t=time.monotonic()
 for fold in range(1,5):
  tr=data[data.fold!=fold];va=data[data.fold==fold];assert not set(tr.strong_group)&set(va.strong_group) and set(tr.label)==set(va.label)=={0,1};ii=np.flatnonzero(data.fold.to_numpy()==fold)
  for name,extras in arms.items():
   X,V=prep(tr,va,extras,gc,True);model,_=factory('xgboost',20260807+fold,tr.label.to_numpy(int));model.fit(X,tr.label.to_numpy(int));q=model.predict_proba(V)[:,1];scores[name][ii]=q;booster=model.get_booster();booster.save_model(str(O/f'{name}_FOLD{fold}.json'));u=booster.get_score(importance_type='weight');usage.extend({'fold':fold,'model':name,'feature':p,'splits':int(u.get(p,0))} for p in pc);folds.append({'fold':fold,'model':name,'n':len(va),'positive':int(va.label.sum()),'AP':float(average_precision_score(va.label,q)),'feature_splits':int(sum(u.get(p,0) for p in pc)),'feature_count_used':int(sum(u.get(p,0)>0 for p in pc))})
  print('fold',fold,'complete',flush=True)
 assert all(np.isfinite(p).all() for p in scores.values());tops={k:set(np.lexsort((ids,-p))[:28]) for k,p in scores.items()}
 def metric(k):
  n=int(sum(y[i] for i in tops[k]));return {'AP':float(average_precision_score(y,scores[k])),'AUROC':float(roc_auc_score(y,scores[k])),'positives_at_28':n,'P_at_28':n/28,'R_at_28':n/int(y.sum())}
 def diff(a,b):
  enters=tops[b]-tops[a];leaves=tops[a]-tops[b];n=int(sum(y[i] for i in enters));l=int(sum(y[i] for i in leaves));return {'delta_AP':metric(b)['AP']-metric(a)['AP'],'changed_accounts':len(enters),'new_positives':n,'lost_positives':l,'net_positives':n-l,'new_positive_groups':int(data.iloc[list(enters)].loc[lambda z:z.label==1,'strong_group'].nunique()),'lost_positive_groups':int(data.iloc[list(leaves)].loc[lambda z:z.label==1,'strong_group'].nunique())}
 out=data[['account_id','label','fold','strong_group']].copy()
 for k,p in scores.items():out[k]=p;out['top_'+k]=[i in tops[k] for i in range(len(y))]
 out.to_parquet(O/'OOF_PAIRED.parquet',index=False);out[(out.top_CONTEXT!=out.top_CYCLE_NEW)|(out.top_V3!=out.top_V3_PLUS_CYCLE_NEW)].merge(f,on='account_id',validate='one_to_one').to_parquet(O/'TOP28_CHANGES.parquet',index=False);pd.DataFrame(usage).to_csv(O/'NEW_FEATURE_MODEL_USAGE.csv',index=False);pd.DataFrame(folds).to_csv(O/'FOLD_METRICS.csv',index=False)
 # Feature availability and variation are reported without using outcome labels.
 z=data[['account_id','fold','strong_group']+pc];coverage=[]
 for col in pc:
  non=z[col].notna();coverage.append({'feature':col,'observed_accounts':int(non.sum()),'observed_groups':int(z.loc[non,'strong_group'].nunique()),'unique_nonnull':int(z[col].nunique()),'missing':int((~non).sum()),'fold1_observed':int((non&z.fold.eq(1)).sum()),'fold2_observed':int((non&z.fold.eq(2)).sum()),'fold3_observed':int((non&z.fold.eq(3)).sum()),'fold4_observed':int((non&z.fold.eq(4)).sum())})
 pd.DataFrame(coverage).to_csv(O/'FEATURE_COVERAGE.csv',index=False)
 result={'status':'POSTHOC_HI_SMALL_DEVELOPMENT_NOT_INDEPENDENT','accounts':len(data),'positives':int(y.sum()),'positive_groups':int(data.loc[data.label.eq(1),'strong_group'].nunique()),'features_added':len(pc),'models':{k:metric(k) for k in scores},'CONTEXT_TO_CYCLE_NEW':diff('CONTEXT','CYCLE_NEW'),'V3_TO_V3_PLUS_CYCLE_NEW':diff('V3','V3_PLUS_CYCLE_NEW'),'CONTEXT_TO_V3_PLUS_CYCLE_NEW':diff('CONTEXT','V3_PLUS_CYCLE_NEW'),'folds':folds,'caveat':'same original folds but posthoc designed following earlier outcomes; one 7-hop witness group, known 7hop surrounding-execution vs 3hop crossfold dependencies in earlier broader feature design; only recorded paths used here; GFP and Context indirect dependencies remain unknown','training_seconds':round(time.monotonic()-t,2),'api_calls':0};save(O/'RESULT.json',result);save(O/'SHA256.json',{p.name:sha(p) for p in sorted(O.iterdir()) if p.is_file() and p.name!='SHA256.json'});print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
