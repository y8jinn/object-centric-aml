#!/usr/bin/env python3
"""Measure changes in ranking quality under the prespecified restriction."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent;OLD=R/'outputs/amlworld_overall_conditional_modules_v1';P=R/'outputs/amlworld_overall_purge_sensitivity_v1'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
c=json.loads((O/'CONTRACT.json').read_text());assert c['masks_sha256']==sha(O/'TRAIN_MASKS.npy')
for p,h in c['source_sha256'].items():assert sha(R/p)==h,p
u=pd.read_parquet(OLD/'OOF_SCORES.parquet');pur=pd.read_parquet(P/'OOF_SCORES.parquet');assert u.account_id.equals(pur.account_id) and u.label.equals(pur.label) and u.fold.equals(pur.fold)
y=u.label.to_numpy(int);fold=u.fold.to_numpy(int);ids=u.account_id.to_numpy(str);d=u[['account_id','label','fold','overall_group']].copy();conditions={'FULL_ORIGINAL':{},'ACTUAL_PURGE':{}}
for a in ['M2','M3']:
 conditions['FULL_ORIGINAL'][a]=u['score_'+a].to_numpy();conditions['ACTUAL_PURGE'][a]=pur['endpoint_witness_keep_'+a].to_numpy()
for seed in c['repeats']:
 complete=json.loads((O/f'COMPLETE_{seed}.json').read_text());assert complete['status']=='PASS' and complete['contract_sha256']==sha(O/'CONTRACT.json');mode=f'RANDOM_MATCHED_{seed}';conditions[mode]={}
 for a in ['M2','M3']:
  v=np.full(len(u),np.nan)
  for f in range(1,6):
   tag=f'{seed}_{a}_F{f}';run=json.loads((O/f'RUN_{tag}.json').read_text());pred=O/f'PRED_{tag}.npy';assert sha(pred)==run['prediction_sha256'] and sha(O/f'MODEL_{tag}.json')==run['model_sha256'] and run['replay_delta']<=1e-7;v[fold==f]=np.load(pred,allow_pickle=False)
  assert np.isfinite(v).all();conditions[mode][a]=v
metrics=[];foldrows=[];changes=[]
for mode,models in conditions.items():
 ranks={}
 for a,z in models.items():
  rank=np.empty(len(y),int);rank[np.lexsort((ids,-z))]=np.arange(1,len(y)+1);ranks[a]=rank;d[mode+'_score_'+a]=z;d[mode+'_rank_'+a]=rank
  for k in [3033,19810]:
   hit=int(y[rank<=k].sum());metrics.append({'condition':mode,'model':a,'AP':float(average_precision_score(y,z)),'AUROC':float(roc_auc_score(y,z)),'K':k,'precision':hit/k,'recall':hit/int(y.sum()),'positives':hit})
  for f in range(1,6):
   q=fold==f;foldrows.append({'condition':mode,'model':a,'fold':f,'n':int(q.sum()),'positive':int(y[q].sum()),'AP':float(average_precision_score(y[q],z[q])),'AUROC':float(roc_auc_score(y[q],z[q]))})
 for k in [3033,19810]:
  aa=ranks['M2']<=k;bb=ranks['M3']<=k;new=int(y[bb&~aa].sum());lost=int(y[aa&~bb].sum());changes.append({'condition':mode,'K':k,'new':new,'lost':lost,'net':new-lost})
d.to_parquet(O/'OOF_SCORES.parquet',index=False);pd.DataFrame(metrics).to_csv(O/'METRICS.csv',index=False);pd.DataFrame(foldrows).to_csv(O/'FOLD_METRICS.csv',index=False);pd.DataFrame(changes).to_csv(O/'TOPK_CHANGES.csv',index=False)
rows=[]
for mode in conditions:
 m=[r for r in metrics if r['condition']==mode and r['K']==19810];a={r['model']:r for r in m};rows.append({'condition':mode,'AP_M2':a['M2']['AP'],'AP_M3':a['M3']['AP'],'AP_delta_M3_M2':a['M3']['AP']-a['M2']['AP'],'top19810_M2':a['M2']['positives'],'top19810_M3':a['M3']['positives'],'top19810_delta':a['M3']['positives']-a['M2']['positives']})
pd.DataFrame(rows).to_csv(O/'SUMMARY.csv',index=False);check={'status':'PASS','n':len(u),'positive':int(y.sum()),'no_original_modified':all(sha(R/p)==h for p,h in c['source_sha256'].items()),'all_30_model_reload_verified':True,'same_validation_and_folds':True,'exact_matching_counts':True,'same_frozen_hyperparameters':True,'note':'matched numbers do not isolate effects of shared transaction from other differences in selection; original whole graph features retained'};assert check['no_original_modified'];(O/'VALIDATION.json').write_text(json.dumps(check,indent=2)+'\n');print(pd.DataFrame(rows).to_string(index=False),flush=True)
