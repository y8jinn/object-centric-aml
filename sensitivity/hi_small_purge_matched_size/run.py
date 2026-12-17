#!/usr/bin/env python3
"""Matched train count/positive count random controls for saved HI-Small purge."""
from pathlib import Path
import gc,hashlib,json,resource,runpy,shutil,sys,time
import numpy as np,pandas as pd,psutil,xgboost as xgb
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent;OLD=R/'outputs/amlworld_overall_conditional_modules_v1';P=R/'outputs/amlworld_overall_purge_sensitivity_v1';SRC=R/'src/overall_conditional_modules.py'; SEEDS=[20261212,20261213,20261214]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def prepare():
 assert not (O/'CONTRACT.json').exists();s=pd.read_parquet(OLD/'FROZEN_SPLITS.parquet');mem=pd.read_parquet(P/'TRAIN_MEMBERSHIP.parquet');assert len(s)==396218 and s.account_id.is_unique and int(s.label.sum())==5943
 n=len(s);fold=s.fold.to_numpy();y=s.label.to_numpy();grp=s.overall_group.to_numpy();masks=np.zeros((len(SEEDS),5,n),bool);rows=[]
 for f in range(1,6):
  training=np.flatnonzero(fold!=f);valid=np.flatnonzero(fold==f);sub=mem[mem.val_fold==f].set_index('account_id');assert len(sub)==len(training);keep=sub.loc[s.account_id.iloc[training],'endpoint_witness_keep'].to_numpy(bool);actual=training[keep];nt=len(actual);np_=int(y[actual].sum());nn=nt-np_;assert nt and np_ and nn and not set(grp[training])&set(grp[valid])
  for ix,seed in enumerate(SEEDS):
   rng=np.random.default_rng(np.random.SeedSequence([seed,f]));pos=training[y[training]==1];neg=training[y[training]==0];chosen=np.concatenate([rng.choice(pos,np_,replace=False),rng.choice(neg,nn,replace=False)]);masks[ix,f-1,chosen]=True;assert masks[ix,f-1].sum()==nt and int(y[chosen].sum())==np_ and not masks[ix,f-1,valid].any()
   known=sub.loc[s.account_id.iloc[chosen],'endpoint_witness_keep'].to_numpy(bool);rows.append({'seed':seed,'fold':f,'train_n':nt,'train_positive':np_,'train_negative':nn,'validation_n':len(valid),'validation_positive':int(y[valid].sum()),'sample_also_in_purged_train':int(known.sum()),'sample_with_recorded_validation_sharing':int((~known).sum()),'purged_train_n':nt,'purged_train_positive':np_})
 np.save(O/'TRAIN_MASKS.npy',masks,allow_pickle=False);pd.DataFrame(rows).to_csv(O/'SELECTION_COUNTS.csv',index=False)
 files=[OLD/'FROZEN_SPLITS.parquet',OLD/'OOF_SCORES.parquet',OLD/'CONTRACT.json',P/'TRAIN_MEMBERSHIP.parquet',P/'OOF_SCORES.parquet',P/'CONTRACT.json',SRC,R/'src/gfp_account_projection_baseline.py'];contract={'status':'FROZEN_BEFORE_TRAINING','question':'Is the reduction of the Process incremental effect under endpoint/witness purge plausibly explained by training sample count and class count?','random_control':'for each original fold, stratified uniformly without replacement from all nonvalidation training accounts, exactly matching actual purge training positive and negative counts; sample includes both shared and nonshared training accounts','repeats':SEEDS,'rng':'numpy default_rng(SeedSequence([seed, fold]))','matching':'same total, positive, negative, validation accounts/fold; other characteristics and dependencies not matched','models':{'M2':883,'M3':995},'fold_model_seed':'20260807 + fold; identical frozen XGBoost hyperparameters, train-fold-only class weight, no feature selection or early stopping','evaluation':'pooled OOF AP, AUROC; K 3033 and 19810 P/R positives, P minus C new/lost/net; paired M3-M2 differences and contrast random-control minus actual purge, fold metrics and seed variation','limitations':['random vs actual purge differs in shared transactions and other account characteristics; not a randomized sharing intervention','same original precomputed full-network features and outcome time window','grouped OOF train/test do not share original group but samples do not preserve complete training groups','observational, repeated HI-Small development exposure','three seeds characterize only these samples; no seed selection by outcome'], 'source_sha256':{str(p.relative_to(R)):sha(p) for p in files},'masks_sha256':sha(O/'TRAIN_MASKS.npy'),'counts_sha256':sha(O/'SELECTION_COUNTS.csv'),'runner_sha256':sha(Path(__file__)),'no_api':True}
 save(O/'CONTRACT.json',contract);print('PREPARED',len(rows),'sampling masks; frozen before training',flush=True);print(pd.DataFrame(rows).to_string(index=False),flush=True)
def train(seed):
 assert seed in SEEDS;c=json.loads((O/'CONTRACT.json').read_text());assert c['runner_sha256']==sha(Path(__file__)) and c['masks_sha256']==sha(O/'TRAIN_MASKS.npy') and c['counts_sha256']==sha(O/'SELECTION_COUNTS.csv')
 for p,h in c['source_sha256'].items():assert sha(R/p)==h,p
 src=SRC.read_text()
 for name in ['FEATURE_STATE_COUNTS.csv','INPUT_VALIDATION.json','RESOURCE_STOP.json']:
  old="O/'"+name+"'";assert old in src;src=src.replace(old,"NEW_OUTPUT/'"+name.replace('.csv',f'_{seed}.csv').replace('.json',f'_{seed}.json')+"'")
 ns={'__name__':'frozen_overall_readonly','__file__':str(SRC),'NEW_OUTPUT':O};exec(compile(src,str(SRC),'exec'),ns);u,X=ns['assemble']();old=pd.read_parquet(OLD/'FROZEN_SPLITS.parquet',columns=['account_id']);assert u.account_id.equals(old.account_id);masks=np.load(O/'TRAIN_MASKS.npy',allow_pickle=False);ix=SEEDS.index(seed);y=u.label.to_numpy(int);fold=u.fold.to_numpy(int);grp=u.overall_group.to_numpy();factory=runpy.run_path(str(R/'src/gfp_account_projection_baseline.py'))['make_gfp_booster'];assert xgb.__version__=='3.2.0';rows=pd.read_csv(O/'SELECTION_COUNTS.csv');print('READY',seed,'shape',X.shape,'rssMiB',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),flush=True)
 for f in range(1,6):
  tr=np.flatnonzero(masks[ix,f-1]);va=np.flatnonzero(fold==f);expected=rows[(rows.seed==seed)&(rows.fold==f)].iloc[0];assert len(tr)==expected.train_n and int(y[tr].sum())==expected.train_positive and not set(grp[tr])&set(grp[va])
  for model,width in c['models'].items():
   tag=f'{seed}_{model}_F{f}';mp=O/f'MODEL_{tag}.json';pp=O/f'PRED_{tag}.npy';rp=O/f'RUN_{tag}.json'
   if rp.exists():
    row=json.loads(rp.read_text());assert sha(mp)==row['model_sha256'] and sha(pp)==row['prediction_sha256'];print('RESUME',tag,flush=True);continue
   assert not mp.exists() and not pp.exists(),f'incomplete checkpoint {tag}';assert shutil.disk_usage(O).free>=10*1024**3 and psutil.virtual_memory().available>=30*1024**3
   start=time.monotonic();model_obj,spec=factory('xgboost',20260807+f,y[tr]);model_obj.fit(X[tr,:width],y[tr]);pred=model_obj.predict_proba(X[va,:width])[:,1];assert np.isfinite(pred).all();model_obj.save_model(str(mp));np.save(pp,pred,allow_pickle=False);replay=xgb.XGBClassifier();replay.load_model(str(mp));delta=float(np.max(np.abs(pred-replay.predict_proba(X[va,:width])[:,1])));assert delta<=1e-7
   row={'seed':seed,'model':model,'fold':f,'train_n':len(tr),'train_positive':int(y[tr].sum()),'validation_n':len(va),'validation_positive':int(y[va].sum()),'seconds':round(time.monotonic()-start,2),'peak_rss_mib':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2),'replay_delta':delta,'model_sha256':sha(mp),'prediction_sha256':sha(pp),'spec':spec};save(rp,row);print('FIT',tag,'seconds',row['seconds'],flush=True);del model_obj,replay,pred;gc.collect()
 save(O/f'COMPLETE_{seed}.json',{'status':'PASS','runs':10,'contract_sha256':sha(O/'CONTRACT.json'),'masks_sha256':sha(O/'TRAIN_MASKS.npy')})
if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 elif sys.argv[1]=='train':train(int(sys.argv[2]))
 else:raise SystemExit('prepare | train SEED')
