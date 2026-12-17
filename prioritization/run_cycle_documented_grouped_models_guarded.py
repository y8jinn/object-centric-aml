#!/usr/bin/env python3
"""Frozen documented-cycle paired XGBoost; only prevalidated split cohorts."""
import hashlib,json,runpy,sys,time
from pathlib import Path
import duckdb,numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
R=Path(__file__).resolve().parents[1];P=R/'outputs/amlworld_cycle_documented_context_protocol_v1';F=R/'outputs/amlworld_cycle_documented_generalized_context_v1';L=R/'outputs/amlworld_cycle_documented_population_v1';O=R/'outputs/amlworld_cycle_documented_grouped_results_v2';G=R/'outputs/amlworld_gfp_account_safe_v1/account_gfp.parquet';SEED=20260807
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def verify(d):
 for n,h in json.loads((d/'SHA256.json').read_text()).items():assert sha(d/n)==h,(d,n)
def metric(y,p,ids):
 k=max(1,int(np.floor(.05*len(y))));order=np.lexsort((ids,-p));hits=int(y[order[:k]].sum());return {'n':len(y),'positive':int(y.sum()),'prevalence':float(y.mean()),'AP':float(average_precision_score(y,p)),'AUROC':float(roc_auc_score(y,p)),'K':k,'positives_at_K':hits,'precision_at_K':hits/k,'recall_at_K':hits/int(y.sum())}
def main():
 assert '--execute' in sys.argv and not O.exists();start=time.monotonic();assert sha(P/'CONTRACT.json')==json.loads((P/'CONTRACT_SHA256.json').read_text())['CONTRACT.json']
 for d in (L,F):verify(d)
 summ=json.loads((L/'SUMMARY.json').read_text())['results'];splits=pd.read_parquet(L/'SPLITS.parquet');features=pd.read_parquet(F/'CONTEXT.parquet');db=duckdb.connect();db.execute('SET threads=2');db.register('needed',splits[['account_id']].drop_duplicates());gfp=db.execute('SELECT g.* FROM read_parquet(?) g JOIN needed n USING(account_id)',[str(G)]).df();cols=[c for c in gfp if c.startswith(('out_mean__','out_max__','in_mean__','in_max__'))];names=json.loads((R/'config/cycle_5hop_context_protocol_v1.json').read_text())['context_features'];assert len(cols)==860 and len(names)==11 and not gfp.account_id.duplicated().any()
 v=R/'outputs/amlworld_cycle_pattern_truth_audit_v2';pat=pd.read_parquet(v/'PATTERN_TX_MATCHES.parquet');blocks=pd.read_parquet(v/'CYCLE_PATTERN_BLOCKS.parquet');ids=set(blocks.loc[blocks.fully_in_target_window&blocks.simple_cycle&blocks.exact_unique,'pattern_id']);pat=pat[pat.pattern_id.isin(ids)];members=pd.concat([pat[['pattern_id','source']].rename(columns={'source':'account_id'}),pat[['pattern_id','target']].rename(columns={'target':'account_id'})]).drop_duplicates()
 for (hop,pop),z in splits.groupby(['hop','population']):
  joined=members.merge(z[['account_id','fold']],on='account_id');assert joined.groupby('pattern_id').fold.nunique().max()<=1,(hop,pop,'documented cycle crosses fold')
 fit=runpy.run_path(str(R/'src/evaluate_bc_detection.py'))['fit_predict'];O.mkdir(mode=0o700)
 (O/'PRETRAIN_SHA256.json').write_text(json.dumps({'contract':sha(P/'CONTRACT.json'),'population_manifest':sha(L/'SHA256.json'),'feature_manifest':sha(F/'SHA256.json'),'gfp':sha(G),'runner':sha(Path(__file__)),'reference_model':sha(R/'src/gfp_account_projection_baseline.py'),'reference_preprocessing':sha(R/'src/evaluate_bc_detection.py'),'test':sha(R/'src/test_amlworld_cycle_generalized_context.py')},indent=2)+'\n')
 results=[]
 for item in summ:
  hop,pop,k=item['hop'],item['population'],item['selected_folds']
  if not k:continue
  data=splits[(splits.hop==hop)&(splits.population==pop)].sort_values('account_id').merge(gfp[['account_id']+cols],on='account_id',validate='one_to_one').merge(features[features.hop==hop][['account_id']+names],on='account_id',validate='one_to_one');assert len(data)==item['accounts'] and data[names].notna().all().all()
  y=data.label.to_numpy(int);ids=data.account_id.to_numpy(str);scores={name:np.full(len(data),np.nan) for name in ('GFP','GFP_CONTEXT')};folds=[]
  for fold in range(1,k+1):
   tr=data[data.fold!=fold];va=data[data.fold==fold];assert set(tr.label)=={0,1} and set(va.label)=={0,1} and not set(tr.strong_group)&set(va.strong_group)
   idx=np.flatnonzero(data.fold.to_numpy()==fold)
   for aug,name in ((False,'GFP'),(True,'GFP_CONTEXT')):scores[name][idx]=fit(tr,va,names,cols,aug,SEED+fold)
   folds.append({'fold':fold,'train':len(tr),'valid':len(va),'valid_positive':int(va.label.sum()),'gfp_AP':float(average_precision_score(va.label,scores['GFP'][idx])),'context_AP':float(average_precision_score(va.label,scores['GFP_CONTEXT'][idx]))})
   print(f'{hop} {pop} fold {fold}/{k} done',flush=True)
  assert all(np.isfinite(x).all() for x in scores.values());mb=metric(y,scores['GFP'],ids);mc=metric(y,scores['GFP_CONTEXT'],ids);orderb=np.lexsort((ids,-scores['GFP']))[:mb['K']];orderc=np.lexsort((ids,-scores['GFP_CONTEXT']))[:mc['K']];inc=set(orderc)-set(orderb);drop=set(orderb)-set(orderc)
  # Descriptive paired group bootstrap: fixed seed, resample whole strong groups.
  rng=np.random.default_rng(SEED);group=data.strong_group.to_numpy();keys=np.unique(group);indices=[np.flatnonzero(group==key) for key in keys];deltas=[]
  for _ in range(2000):
   res=np.concatenate([indices[i] for i in rng.integers(0,len(keys),len(keys))]);yb=y[res]
   if len(np.unique(yb))<2:continue
   deltas.append(float(average_precision_score(yb,scores['GFP_CONTEXT'][res])-average_precision_score(yb,scores['GFP'][res])))
  result={'hop':hop,'population':pop,'folds':k,'GFP':mb,'GFP_CONTEXT':mc,'delta_AP':mc['AP']-mb['AP'],'delta_AUROC':mc['AUROC']-mb['AUROC'],'delta_P_at_K':mc['precision_at_K']-mb['precision_at_K'],'delta_R_at_K':mc['recall_at_K']-mb['recall_at_K'],'new_positives':int(sum(y[x] for x in inc)),'lost_positives':int(sum(y[x] for x in drop)),'net_positives':int(sum(y[x] for x in inc)-sum(y[x] for x in drop)),'group_bootstrap_delta_AP_95percentile':np.quantile(deltas,[.025,.975]).tolist() if deltas else None,'valid_bootstrap_draws':len(deltas),'bootstrap_is_exploratory':True,'fold_results':folds}
  results.append(result);tag=f'hop{hop}_{pop}';pd.DataFrame({'account_id':ids,'label':y,'strong_group':group,'fold':data.fold,'GFP':scores['GFP'],'GFP_CONTEXT':scores['GFP_CONTEXT']}).to_parquet(O/f'{tag}_OOF.parquet',index=False);(O/f'{tag}_RESULT.json').write_text(json.dumps(result,indent=2)+'\n');print('RESULT',json.dumps(result,ensure_ascii=False),flush=True)
 (O/'SUMMARY.json').write_text(json.dumps({'status':'COMPLETE_DEVELOPMENT_NOT_INDEPENDENT','results':results,'not_run':[{'hop':x['hop'],'population':x['population'],'reason':'prespecified group split did not yield both classes'} for x in summ if not x['selected_folds']],'elapsed_seconds':round(time.monotonic()-start,2),'no_external_validation':True,'api_calls':0},indent=2)+'\n');(O/'SHA256.json').write_text(json.dumps({p.name:sha(p) for p in sorted(O.iterdir()) if p.is_file()},indent=2)+'\n')
if __name__=='__main__':main()
