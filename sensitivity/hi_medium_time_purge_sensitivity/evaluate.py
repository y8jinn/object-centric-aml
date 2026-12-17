"""Measure changes in ranking quality under the prespecified restriction."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent;B=R/'outputs/amlworld_hi_medium_validation_v1';D=B/'13_overall_models'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
contract=json.loads((O/'TRAIN_CONTRACT.json').read_text());assert sha(O/'COHORT_AND_PURGE.parquet')==contract['membership'];c=pd.read_parquet(O/'COHORT_AND_PURGE.parquet');old=pd.read_parquet(D/'OOF_AVAILABLE_ARMS.parquet');assert len(c)==len(old)==1671263 and c.account_id.equals(old.account_id) and c.label.equals(old.label) and c.fold.equals(old.fold)
y=c.label.to_numpy(int);ids=c.account_id.to_numpy(str);fold=c.fold.to_numpy(int);eligible=c.eligible.to_numpy(bool);budgets=[3033,83563];metrics=[];foldmetrics=[];changes=[];allout=[]
for mode in contract['modes']:
 done=json.loads((O/f'COMPLETE_{mode}.json').read_text());assert done['status']=='PASS' and done['runs']==15 and done['train_contract_sha256']==sha(O/'TRAIN_CONTRACT.json');sel=np.ones(len(c),bool) if mode=='DIRECT_WITNESS_PURGE' else eligible;out=c.loc[sel,['account_id','label','fold','group_id','last_tx','eligible']].reset_index(drop=True);yy=y[sel];ii=ids[sel]
 for arm in contract['models']:
  score=np.full(len(c),np.nan)
  for f in range(1,6):
   va=(fold==f)&sel;tag=f'{mode}_{arm}_F{f}';p=O/f'PRED_{tag}.npy';r=json.loads((O/f'RUN_{tag}.json').read_text());assert sha(p)==r['prediction_sha256'] and sha(O/f'MODEL_{tag}.json')==r['model_sha256'] and r['replay_max_diff']<=1e-7;v=np.load(p,allow_pickle=False);assert len(v)==va.sum();score[va]=v
  s=score[sel];assert np.isfinite(s).all();rank=np.empty(len(s),int);rank[np.lexsort((ii,-s))]=np.arange(1,len(s)+1);out[f'score_{arm}']=s;out[f'rank_{arm}']=rank
  for f in range(1,6):
   mask=out.fold.to_numpy()==f;foldmetrics.append({'condition':mode,'model':arm,'fold':f,'n':int(mask.sum()),'positives':int(yy[mask].sum()),'AP':float(average_precision_score(yy[mask],s[mask])),'AUROC':float(roc_auc_score(yy[mask],s[mask]))})
  for k in budgets:
   hits=int(yy[rank<=k].sum());metrics.append({'condition':mode,'model':arm,'n':len(yy),'positive':int(yy.sum()),'AP':float(average_precision_score(yy,s)),'AUROC':float(roc_auc_score(yy,s)),'K':k,'precision':hits/k,'recall':hits/int(yy.sum()),'positives':hits})
 for a,b in [('M0','M2'),('M2','M3'),('M0','M3')]:
  for k in budgets:
   aa=out[f'rank_{a}'].to_numpy()<=k;bb=out[f'rank_{b}'].to_numpy()<=k;new=int(yy[bb&~aa].sum());lost=int(yy[aa&~bb].sum());changes.append({'condition':mode,'comparison':a+'→'+b,'K':k,'new':new,'lost':lost,'net':new-lost})
 out.insert(0,'condition',mode);allout.append(out)
pd.concat(allout,ignore_index=True).to_parquet(O/'OOF_SCORES.parquet',index=False);pd.DataFrame(metrics).to_csv(O/'METRICS.csv',index=False);pd.DataFrame(foldmetrics).to_csv(O/'FOLD_METRICS.csv',index=False);pd.DataFrame(changes).to_csv(O/'TOPK_CHANGES.csv',index=False)
result={'status':'PASS','models_reloaded':45,'all_conditions_same_accounts_within_condition':True,'unique_account_condition':not pd.concat(allout).duplicated(['condition','account_id']).any(),'all_original_inputs_unchanged':all(sha(R/p)==h for p,h in json.loads((O/'CONTRACT.json').read_text())['input_sha256'].items()),'membership_reused_and_verified':True,'limitations':'other time features and global graph preserved, heldout TX and saved witness control only, not independent prospective validation'}
assert result['unique_account_condition'] and result['all_original_inputs_unchanged'];(O/'VALIDATION.json').write_text(json.dumps(result,indent=2)+'\n');print('METRICS\n'+pd.DataFrame(metrics).to_string(index=False)+'\nCHANGES\n'+pd.DataFrame(changes).to_string(index=False),flush=True)
