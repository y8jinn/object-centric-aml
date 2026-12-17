#!/usr/bin/env python3
"""Train frozen overall configurations with precomputed purge membership."""
import gc,hashlib,json,resource,runpy,time
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent;OLD=R/'outputs/amlworld_overall_conditional_modules_v1';SRC=R/'src/overall_conditional_modules.py'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
assert (O/'TRAIN_MEMBERSHIP.parquet').is_file() and (O/'BOOTSTRAP_SUMMARY.csv').is_file()
before={p.name:sha(p) for p in [OLD/'FEATURE_STATE_COUNTS.csv',OLD/'INPUT_VALIDATION.json',OLD/'OOF_SCORES.parquet',OLD/'FROZEN_SPLITS.parquet',OLD/'CONTRACT.json']}
contract={'scope':'retrospective sensitivity, same frozen folds and validation accounts; precomputed full-network features retained','primary':'remove training accounts with target-window direct TX to validation OR overlapping recorded fan-in anchor/cycle path witnesses','secondary':'remove complete existing overall_group for each such training account','limitations':['feature provenance beyond saved witnesses not covered','Sep1 warmup direct transactions not purged','indirect/shared full-graph features retained','not independent testing','train sample size and class prevalence change'], 'modes':['endpoint_witness_keep','group_witness_keep'],'widths':{'M0':860,'M2':883,'M3':995},'seeds':'20260807+fold','source_code':sha(SRC),'membership':sha(O/'TRAIN_MEMBERSHIP.parquet'),'old_files':before,'no_new_features':True,'bootstrap_replicates':2000,'K':[3033,19810]}
cp=O/'CONTRACT.json'
if cp.exists():assert json.loads(cp.read_text())==contract
else:save(cp,contract)
# Run the verified original assembler, redirecting its two informational outputs
# and resource-stop marker to this new directory. Never write into OLD.
src=SRC.read_text()
for name in ['FEATURE_STATE_COUNTS.csv','INPUT_VALIDATION.json','RESOURCE_STOP.json']:
 old="O/'"+name+"'"; assert old in src;src=src.replace(old,"NEW_OUTPUT/'"+name+"'")
ns={'__name__':'frozen_overall_readonly','__file__':str(SRC),'NEW_OUTPUT':O};exec(compile(src,str(SRC),'exec'),ns)
u,X=ns['assemble'](); assert (u.account_id==pd.read_parquet(OLD/'OOF_SCORES.parquet',columns=['account_id']).account_id).all()
members=pd.read_parquet(O/'TRAIN_MEMBERSHIP.parquet');y=u.label.to_numpy(int);fold=u.fold.to_numpy(int);ids=u.account_id.to_numpy(str)
factory=runpy.run_path(str(R/'src/gfp_account_projection_baseline.py'))['make_gfp_booster']
import xgboost
assert xgboost.__version__=='3.2.0'
rows=[]
for mode in contract['modes']:
 for f in range(1,6):
  sub=members[members.val_fold==f].set_index('account_id'); assert len(sub)==int((fold!=f).sum())
  sel=sub.loc[u.loc[fold!=f,'account_id'],mode].to_numpy(bool); tr=np.flatnonzero(fold!=f)[sel];va=np.flatnonzero(fold==f)
  assert len(set(u.overall_group.iloc[tr])&set(u.overall_group.iloc[va]))==0 and len(np.unique(y[tr]))==2
  for model,width in contract['widths'].items():
   tag=f'{mode}_{model}_fold{f}';mp=O/f'MODEL_{tag}.json';pp=O/f'PRED_{tag}.npy';rp=O/f'RUN_{tag}.json'
   if rp.exists():
    row=json.loads(rp.read_text()); assert sha(mp)==row['model_sha256'] and sha(pp)==row['prediction_sha256'];rows.append(row);continue
   if mp.exists() or pp.exists():raise RuntimeError('Incomplete checkpoint: '+tag)
   start=time.monotonic();mod,spec=factory('xgboost',20260807+f,y[tr]);mod.fit(X[tr,:width],y[tr]);pred=mod.predict_proba(X[va,:width])[:,1];assert np.isfinite(pred).all()
   booster=mod.get_booster();assert any('"split"' in x for x in booster.get_dump(dump_format='json'));booster.save_model(str(mp));np.save(pp,pred,allow_pickle=False)
   replay=xgboost.XGBClassifier();replay.load_model(str(mp));p2=replay.predict_proba(X[va,:width])[:,1];delta=float(np.max(np.abs(pred-p2)));assert delta<=1e-7
   row={'mode':mode,'model':model,'fold':f,'width':width,'train_n':len(tr),'train_positive':int(y[tr].sum()),'valid_n':len(va),'valid_positive':int(y[va].sum()),'scale_pos_weight':float((len(tr)-y[tr].sum())/y[tr].sum()),'seed':20260807+f,'seconds':round(time.monotonic()-start,2),'peak_rss_mib':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2),'replay_max_abs_delta':delta,'unique_scores':int(np.unique(pred).size),'model_sha256':sha(mp),'prediction_sha256':sha(pp),'spec':spec};save(rp,row);rows.append(row)
   print('FIT',tag,'seconds',row['seconds'],'train',len(tr),'positive',row['train_positive'],'rss_mib',row['peak_rss_mib'],flush=True);del mod,booster,replay,pred,p2;gc.collect()
pd.DataFrame(rows).to_csv(O/'RUNS.csv',index=False)
original=pd.read_parquet(OLD/'OOF_SCORES.parquet');out=original[['account_id','label','fold','overall_group']].copy();metrics=[];foldmetrics=[];changes=[]
for mode in contract['modes']:
 for model in contract['widths']:
  score=np.full(len(u),np.nan)
  for f in range(1,6):
   va=fold==f;score[va]=np.load(O/f'PRED_{mode}_{model}_fold{f}.npy',allow_pickle=False)
  assert np.isfinite(score).all();out[mode+'_'+model]=score; rank=np.empty(len(u),np.int64);rank[np.lexsort((ids,-score))]=np.arange(1,len(u)+1);out[mode+'_rank_'+model]=rank
  for f in range(1,6):
   z=fold==f;foldmetrics.append({'mode':mode,'model':model,'fold':f,'positive':int(y[z].sum()),'n':int(z.sum()),'AP':float(average_precision_score(y[z],score[z])),'AUROC':float(roc_auc_score(y[z],score[z]))})
  for k in contract['K']:
   hits=int(y[rank<=k].sum());metrics.append({'mode':mode,'model':model,'AP':float(average_precision_score(y,score)),'AUROC':float(roc_auc_score(y,score)),'K':k,'P@K':hits/k,'R@K':hits/int(y.sum()),'positives_at_K':hits})
 for a,b in [('M0','M2'),('M2','M3'),('M0','M3')]:
  for k in contract['K']:
   x=out[mode+'_rank_'+a].to_numpy()<=k;z=out[mode+'_rank_'+b].to_numpy()<=k;new=int(y[z&~x].sum());lost=int(y[x&~z].sum());changes.append({'mode':mode,'comparison':a+'→'+b,'K':k,'new_positives':new,'lost_positives':lost,'net_positives':new-lost})
out.to_parquet(O/'OOF_SCORES.parquet',index=False);pd.DataFrame(metrics).to_csv(O/'METRICS.csv',index=False);pd.DataFrame(foldmetrics).to_csv(O/'FOLD_METRICS.csv',index=False);pd.DataFrame(changes).to_csv(O/'TOPK_CHANGES.csv',index=False)
assert before=={p:sha(OLD/p) for p in before};save(O/'VALIDATION.json',{'old_hashes_unchanged':True,'all_models_reload_reproduce':True,'all_oof_finite':True,'per_fold_train_validation_equal_across_arms':True,'membership_sha256':sha(O/'TRAIN_MEMBERSHIP.parquet'),'source_files_verified':True})
print('METRICS\n',pd.DataFrame(metrics).to_string(index=False),'\nCHANGES\n',pd.DataFrame(changes).to_string(index=False),flush=True)
