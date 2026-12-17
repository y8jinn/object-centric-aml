#!/usr/bin/env python3
"""Same HI target-specific G/G+C/G+C+P on Medium, with frozen grouped OOF."""
from pathlib import Path
import gc,hashlib,json,runpy,sys,time
import duckdb,numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent;SEED=20260807
assert len(sys.argv)==2 and sys.argv[1] in ('fanin','cycle')
REQUESTED=sys.argv[1];OUT=O/'18_typology_models'/REQUESTED
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def run():
 import xgboost
 assert xgboost.__version__=='3.2.0'
 assert not OUT.exists();OUT.mkdir(parents=True);s=pd.read_parquet(O/'08_splits/SPLITS.parquet');summary=json.loads((O/'08_splits/SUMMARY.json').read_text());co=pd.read_parquet(O/'06_cohort/COHORT_LABEL_FREE.parquet');orig=json.loads((R/'outputs/amlworld_typology_target_supervised_v1/FEATURE_SETS.json').read_text());assert [len(orig['fanin'][x]) for x in ('G','G_A','G_A_P')]==[860,870,970] and [len(orig['cycle'][x]) for x in ('G','G_A','G_A_P')]==[860,871,883]
 files=[O/'08_splits/SPLITS.parquet',O/'08_splits/SUMMARY.json',O/'06_cohort/COHORT_LABEL_FREE.parquet',O/'09_account_gfp/account_gfp.parquet',R/'outputs/amlworld_typology_target_supervised_v1/FEATURE_SETS.json',R/'src/evaluate_bc_detection.py',R/'src/gfp_account_projection_baseline.py',Path(__file__)]
 files += ([O/'10_fanin_context/fanin_context.parquet',O/'14_fanin_process/PROCESS_FEATURES.parquet',O/'14_fanin_process/VALIDATION.json'] if REQUESTED=='fanin' else [O/'11_cycle_context/CONTEXT.parquet',O/'12_cycle_process12/PROCESS_FEATURES.parquet'])
 assert all(p.exists() for p in files)
 if REQUESTED=='fanin': assert json.loads((O/'14_fanin_process/VALIDATION.json').read_text())['status']=='PASS'
 save(OUT/'CONTRACT.json',{'scope':'HI-Medium candidate-specific supervised documented pattern labels, existing matched feature definitions, retrospective OOF', 'groups':'frozen same-HI-policy 5-fold fanin / 4-fold cycle seed 20260807; held if any fold lacks classes', 'model':'HI fixed XGB 200 trees depth6 learning_rate0.1; class weight train fold; no early stopping or tuning','missing':'Fan-in native NaN; Cycle original GFP zero and extra features train-fold median, all-missing column 0','K':'floor 5% of original candidate count before excluding UNKNOWN','feature_counts':{'fanin':[860,870,970],'cycle':[860,871,883]},'source_sha256':{str(p.relative_to(R)):sha(p) for p in files},'label_selection_blind':True,'API':False})
 (OUT/'FEATURE_SETS.json').write_text(json.dumps(orig,indent=2)+'\n')
 factory=runpy.run_path(str(R/'src/gfp_account_projection_baseline.py'))['make_gfp_booster'];prep=runpy.run_path(str(R/'src/evaluate_bc_detection.py'))['features'];metrics=[];foldmetrics=[];allout=[];changes=[];holds={}
 for task,typ in [('FANIN_PATTERN','fanin'),('CYCLE_PATTERN','cycle')]:
  if typ!=REQUESTED: continue
  info=summary[task]
  if not info['feasible']:
   holds[task]=info;print('HOLD',task,info['reason'],flush=True);continue
  z=s[s.task.eq(task)].sort_values('account_id').reset_index(drop=True);assert z.account_id.is_unique and len(z)==info['eligible'];gn=orig[typ]['G'];ca=orig[typ]['G_A'][860:];pa=orig[typ]['G_A_P'][len(orig[typ]['G_A']):]
  db=duckdb.connect();db.execute('SET threads=2');db.execute("SET memory_limit='12GB'");db.register('desired',z[['account_id']]);p=O/'09_account_gfp/account_gfp.parquet';quoted=','.join('g."'+x.replace('"','""')+'"' for x in gn)
  g=db.execute(f'SELECT g.account_id,{quoted} FROM read_parquet(?) g JOIN desired d USING(account_id)',[str(p)]).df();db.close();assert len(g)==len(z) and g.account_id.is_unique
  ctx=pd.read_parquet(O/('10_fanin_context/fanin_context.parquet' if typ=='fanin' else '11_cycle_context/CONTEXT.parquet'));ctx=ctx if typ=='fanin' else ctx[ctx.hop.eq(3)];proc=pd.read_parquet(O/('14_fanin_process/PROCESS_FEATURES.parquet' if typ=='fanin' else '12_cycle_process12/PROCESS_FEATURES.parquet'))
  assert ctx.account_id.is_unique and proc.account_id.is_unique and set(ca)<=set(ctx) and set(pa)<=set(proc)
  d=z.merge(g,on='account_id',validate='one_to_one').merge(ctx[['account_id']+ca],on='account_id',validate='one_to_one').merge(proc[['account_id']+pa],on='account_id',validate='one_to_one');assert len(d)==len(z) and d.account_id.equals(z.account_id)
  y=d.label.to_numpy(int);fold=d.fold.to_numpy(int);ids=d.account_id.to_numpy(str);group=d.group_id.to_numpy(str);models={};taskdir=OUT/task;taskdir.mkdir();K=max(1,int(co[typ if typ=='fanin' else 'cycle3'].sum())//20);assert K<=len(d)
  for model in ('G','G_A','G_A_P'):
   cols=orig[typ][model];assert len(set(cols))==len(cols) and all(x in d for x in cols);score=np.full(len(d),np.nan)
   for f in sorted(set(fold)):
    tr=fold!=f;va=~tr;assert not set(group[tr])&set(group[va]) and set(y[tr])==set(y[va])=={0,1}
    if typ=='cycle':
     extras=cols[860:];X,V=prep(d.loc[tr],d.loc[va],extras,gn,bool(extras));assert list(X)==cols and list(V)==cols
    else:X=d.loc[tr,cols].to_numpy(dtype=np.float32);V=d.loc[va,cols].to_numpy(dtype=np.float32);assert not np.isinf(X).any() and not np.isinf(V).any()
    mod,spec=factory('xgboost',SEED+int(f),y[tr]);begin=time.monotonic();mod.fit(X,y[tr]);prediction=mod.predict_proba(V)[:,1];assert np.isfinite(prediction).all();score[va]=prediction
    mp=taskdir/f'{model}_fold{f}.json';pp=taskdir/f'{model}_fold{f}_pred.npy';mod.get_booster().save_model(str(mp));np.save(pp,prediction,allow_pickle=False)
    # Independently reload to verify OOF predictions.
    replay=xgboost.Booster();replay.load_model(str(mp));replay_pred=replay.predict(xgboost.DMatrix(V,feature_names=list(V.columns) if hasattr(V,'columns') else None));err=float(np.max(np.abs(prediction-replay_pred)));assert err<=1e-6
    save(taskdir/f'{model}_fold{f}_run.json',{'fold':int(f),'train':int(tr.sum()),'validation':int(va.sum()),'train_positives':int(y[tr].sum()),'valid_positives':int(y[va].sum()),'width':len(cols),'seed':SEED+int(f),'seconds':round(time.monotonic()-begin,2),'replay_max_abs_delta':err,'model_sha256':sha(mp),'pred_sha256':sha(pp),'spec':spec});foldmetrics.append({'task':task,'model':model,'fold':int(f),'n':int(va.sum()),'positive':int(y[va].sum()),'AP':float(average_precision_score(y[va],prediction)),'AUROC':float(roc_auc_score(y[va],prediction))});print('FIT',task,model,int(f),flush=True);del X,V,mod,replay;gc.collect()
   assert np.isfinite(score).all();order=np.lexsort((ids,-score));rank=np.empty(len(ids),int);rank[order]=np.arange(1,len(ids)+1);top=rank<=K;hit=int(y[top].sum());metrics.append({'task':task,'model':model,'accounts':len(y),'positive':int(y.sum()),'AP':float(average_precision_score(y,score)),'AUROC':float(roc_auc_score(y,score)),'K':K,'precision_at_K':hit/K,'recall_at_K':hit/int(y.sum()),'positive_at_K':hit});models[model]=top;allout.append(pd.DataFrame({'task':task,'model':model,'account_id':ids,'group_id':group,'fold':fold,'label':y,'score':score,'rank':rank,'top_K':top}))
  for a,b in [('G','G_A'),('G_A','G_A_P'),('G','G_A_P')]:
   new=int(y[models[b]&~models[a]].sum());lost=int(y[models[a]&~models[b]].sum());changes.append({'task':task,'comparison':a+'->'+b,'K':K,'new_positive':new,'lost_positive':lost,'net_positive':new-lost})
  del d,g,ctx,proc;gc.collect()
 save(OUT/'HOLDS.json',holds);pd.DataFrame(metrics).to_csv(OUT/'METRICS.csv',index=False);pd.DataFrame(foldmetrics).to_csv(OUT/'FOLD_METRICS.csv',index=False);pd.DataFrame(changes).to_csv(OUT/'TOPK_CHANGES.csv',index=False)
 if allout:pd.concat(allout,ignore_index=True).to_parquet(OUT/'OOF_SCORES.parquet',index=False)
 print('TYPOLOGY_COMPLETE',json.dumps({'holds':list(holds),'metrics':metrics},ensure_ascii=False),flush=True)
if __name__=='__main__':run()
