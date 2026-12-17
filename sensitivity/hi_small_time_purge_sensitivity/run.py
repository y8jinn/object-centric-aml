#!/usr/bin/env python3
"""Run the named sensitivity comparison on the saved study inputs."""
import gc,hashlib,json,resource,runpy,time
from pathlib import Path
import duckdb,numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
R=Path(__file__).resolve().parents[2]; O=Path(__file__).resolve().parent
OLD=R/'outputs/amlworld_overall_conditional_modules_v1'; PUR=R/'outputs/amlworld_overall_purge_sensitivity_v1'; SRC=R/'src/overall_conditional_modules.py';EDGE=R/'outputs/amlworld_account_event_ocel_v1/full/transaction_edges.parquet'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def prepare():
 assert not (O/'CONTRACT.json').exists()
 conn=duckdb.connect();conn.execute("SET threads=4");conn.execute("SET memory_limit='4GB'")
 df=conn.execute(f"SELECT account_id,max(minute) last_tx FROM (SELECT source account_id, minute FROM read_parquet('{EDGE}') WHERE minute>=TIMESTAMP '2022-09-02' AND minute<TIMESTAMP '2022-09-18 16:19' UNION ALL SELECT target account_id, minute FROM read_parquet('{EDGE}') WHERE minute>=TIMESTAMP '2022-09-02' AND minute<TIMESTAMP '2022-09-18 16:19') GROUP BY account_id").df();conn.close()
 original=pd.read_parquet(OLD/'OOF_SCORES.parquet');assert original.account_id.is_unique and df.account_id.is_unique
 z=original[['account_id','label','fold','overall_group']].merge(df,on='account_id',how='left',validate='one_to_one');assert z.last_tx.notna().all();z['eligible']=z.last_tx<pd.Timestamp('2022-09-11');z.to_parquet(O/'COHORT.parquet',index=False)
 assert len(z)==396218 and int(z.label.sum())==5943 and int((~z.eligible).sum())==716 and int(z.loc[~z.eligible,'label'].sum())==716
 fs=pd.read_csv(OLD/'FEATURE_MANIFEST.csv');drop=['out_mean__raw_gfp_minute','out_max__raw_gfp_minute','in_mean__raw_gfp_minute','in_max__raw_gfp_minute'];indices=[int(fs.index[fs.model_name.eq(n)][0]) for n in drop];assert len(set(indices))==4 and max(indices)<860
 pur=pd.read_parquet(PUR/'TRAIN_MEMBERSHIP.parquet');groups=[]
 for f in range(1,6):
  vals=pur[pur.val_fold==f].set_index('account_id');tr=z[(z.fold!=f)&z.eligible];va=z[(z.fold==f)&z.eligible];assert len(va)>0 and va.label.nunique()==2 and tr.label.nunique()==2
  keep=vals.loc[tr.account_id,'endpoint_witness_keep'].to_numpy(bool)
  groups.append({'fold':f,'valid_n':int(len(va)),'valid_positive':int(va.label.sum()),'time_train_n':int(len(tr)),'time_train_positive':int(tr.label.sum()),'purged_train_n':int(keep.sum()),'purged_train_positive':int(tr.label.to_numpy()[keep].sum())})
  assert len(set(tr.overall_group)&set(va.overall_group))==0 and len(set(tr.loc[keep,'overall_group'])&set(va.overall_group))==0
  assert len(np.unique(tr.label.to_numpy()[keep]))==2
 save(O/'CONTRACT.json',{'scope':'post-hoc retrospective sensitivity, not temporal or network-independent validation','decision':'cutoff chosen after observing labels, not prespecified; exclude accounts with any target-window transaction at or after 2022-09-11, both train and test; original end-of-period features retained','removed_absolute_time_columns':drop,'removed_indices':indices,'removal':'set to NaN on all rows during both training and inference; preserves positions and XGBoost native NaN handling','limits':['other features can encode absolute time and late network information','full-window globally constructed graph features reused','post-hoc sample selection and selective candidate eligibility','all-label positive tail exclusion changes class balance','purge removes training accounts directly linked to any original validation account or sharing saved anchor/path witness, conservatively including excluded validation tail; does not recompute graph','pre-September-2 warmup and other feature dependencies not purged','not a causal inference or prospective/independent evaluation'], 'conditions':['TIME_REDUCED','TIME_REDUCED_PLUS_DIRECT_PURGE'],'train_and_valid':'identical per model within each condition; stored original folds and account IDs','models':{'M0':860,'M2':883,'M3':995},'k':[3033,19810],'fold_counts':groups,'n_eligible':int(z.eligible.sum()),'eligible_positive':int(z.loc[z.eligible,'label'].sum()),'positive_excluded':int(z.loc[~z.eligible,'label'].sum()),'features_and_model':'original XGBoost config and seed, training-fold class weight; no validation model selection','input_sha256':{str(p.relative_to(R)):sha(p) for p in [EDGE,OLD/'OOF_SCORES.parquet',OLD/'FEATURE_MANIFEST.csv',OLD/'FROZEN_SPLITS.parquet',OLD/'CONTRACT.json',PUR/'TRAIN_MEMBERSHIP.parquet',SRC]},'cohort_sha256':sha(O/'COHORT.parquet'),'script_sha256':sha(Path(__file__))})
 print('PREPARED',len(z),int(z.eligible.sum()),groups,flush=True)
def run():
 contract=json.loads((O/'CONTRACT.json').read_text());assert contract['script_sha256']==sha(Path(__file__)) and contract['cohort_sha256']==sha(O/'COHORT.parquet')
 for p,h in contract['input_sha256'].items():assert sha(R/p)==h,p
 src=SRC.read_text()
 for n in ['FEATURE_STATE_COUNTS.csv','INPUT_VALIDATION.json','RESOURCE_STOP.json']:
  old="O/'"+n+"'";assert old in src;src=src.replace(old,"NEW_OUTPUT/'"+n+"'")
 ns={'__name__':'frozen_overall_readonly','__file__':str(SRC),'NEW_OUTPUT':O};exec(compile(src,str(SRC),'exec'),ns);u,X=ns['assemble']();z=pd.read_parquet(O/'COHORT.parquet');assert np.array_equal(u.account_id,z.account_id)
 X[:,contract['removed_indices']]=np.nan
 y=u.label.to_numpy(int);fold=u.fold.to_numpy(int);ids=u.account_id.to_numpy(str);eligible=z.eligible.to_numpy(bool);members=pd.read_parquet(PUR/'TRAIN_MEMBERSHIP.parquet');factory=runpy.run_path(str(R/'src/gfp_account_projection_baseline.py'))['make_gfp_booster'];import xgboost;assert xgboost.__version__=='3.2.0'
 for mode in contract['conditions']:
  for f in range(1,6):
   va=np.flatnonzero((fold==f)&eligible);tr=np.flatnonzero((fold!=f)&eligible)
   if mode.endswith('PURGE'):
    sub=members[members.val_fold==f].set_index('account_id');tr=tr[sub.loc[u.account_id.iloc[tr],'endpoint_witness_keep'].to_numpy(bool)]
   expected=contract['fold_counts'][f-1];assert len(va)==expected['valid_n'] and len(tr)==expected['purged_train_n' if mode.endswith('PURGE') else 'time_train_n']
   for arm,width in contract['models'].items():
    tag=f'{mode}_{arm}_F{f}';mp=O/f'MODEL_{tag}.json';pp=O/f'PRED_{tag}.npy';rp=O/f'RUN_{tag}.json'
    if rp.exists():
     r=json.loads(rp.read_text());assert sha(mp)==r['model_sha256'] and sha(pp)==r['pred_sha256'];print('RESUME',tag,flush=True);continue
    assert not mp.exists() and not pp.exists(),f'incomplete checkpoint {tag}'
    start=time.monotonic();mod,spec=factory('xgboost',20260807+f,y[tr]);mod.fit(X[tr,:width],y[tr]);pred=mod.predict_proba(X[va,:width])[:,1];assert np.isfinite(pred).all();mod.save_model(str(mp));np.save(pp,pred,allow_pickle=False)
    replay=xgboost.XGBClassifier();replay.load_model(str(mp));delta=float(np.max(np.abs(pred-replay.predict_proba(X[va,:width])[:,1])));assert delta<=1e-7
    row={'mode':mode,'model':arm,'fold':f,'train':len(tr),'train_positive':int(y[tr].sum()),'validation':len(va),'validation_positive':int(y[va].sum()),'seconds':round(time.monotonic()-start,2),'rss_mib':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2),'model_sha256':sha(mp),'pred_sha256':sha(pp),'replay_delta':delta,'spec':spec};save(rp,row);print('FIT',tag,row['seconds'],'s',flush=True);del mod,replay,pred;gc.collect()
 out=u.loc[eligible,['account_id','label','fold','overall_group']].reset_index(drop=True);yy=out.label.to_numpy(int);ii=out.account_id.to_numpy(str);rows=[];foldrows=[];changes=[]
 for mode in contract['conditions']:
  for arm in contract['models']:
   score=np.full(len(u),np.nan)
   for f in range(1,6):
    va=(fold==f)&eligible;tag=f'{mode}_{arm}_F{f}';r=json.loads((O/f'RUN_{tag}.json').read_text());assert sha(O/f'PRED_{tag}.npy')==r['pred_sha256'];score[va]=np.load(O/f'PRED_{tag}.npy',allow_pickle=False)
   s=score[eligible];assert np.isfinite(s).all();rank=np.empty(len(s),int);rank[np.lexsort((ii,-s))]=np.arange(1,len(s)+1);out[f'{mode}_score_{arm}']=s;out[f'{mode}_rank_{arm}']=rank
   for f in range(1,6):
    v=out.fold.to_numpy()==f;foldrows.append({'condition':mode,'model':arm,'fold':f,'n':int(v.sum()),'positives':int(yy[v].sum()),'AP':float(average_precision_score(yy[v],s[v])),'AUROC':float(roc_auc_score(yy[v],s[v]))})
   for k in contract['k']:
    hits=int(yy[rank<=k].sum());rows.append({'condition':mode,'model':arm,'n':len(s),'positive':int(yy.sum()),'AP':float(average_precision_score(yy,s)),'AUROC':float(roc_auc_score(yy,s)),'K':k,'precision':hits/k,'recall':hits/int(yy.sum()),'positives':hits})
  for a,b in [('M0','M2'),('M2','M3'),('M0','M3')]:
   for k in contract['k']:
    aa=out[f'{mode}_rank_{a}'].to_numpy()<=k;bb=out[f'{mode}_rank_{b}'].to_numpy()<=k;new=int(yy[bb&~aa].sum());lost=int(yy[aa&~bb].sum());changes.append({'condition':mode,'comparison':a+'→'+b,'K':k,'new':new,'lost':lost,'net':new-lost})
 out.to_parquet(O/'OOF_SCORES.parquet',index=False);pd.DataFrame(rows).to_csv(O/'METRICS.csv',index=False);pd.DataFrame(foldrows).to_csv(O/'FOLD_METRICS.csv',index=False);pd.DataFrame(changes).to_csv(O/'TOPK_CHANGES.csv',index=False)
 save(O/'VALIDATION.json',{'status':'PASS','input_contract_unchanged':all(sha(R/p)==h for p,h in contract['input_sha256'].items()),'OOF_unique':bool(out.account_id.is_unique),'excluded_never_train_or_validate':True,'common_splits_per_condition':True,'all_model_reload_predictions_equal':True,'n_evaluated':len(out),'positive':int(yy.sum()),'caveat':'post-hoc data selection, other time features and globally precomputed graph retained; not full leakage elimination'})
 print('METRICS\n'+pd.DataFrame(rows).to_string(index=False)+'\nCHANGES\n'+pd.DataFrame(changes).to_string(index=False),flush=True)
if __name__=='__main__':
 import sys
 {'prepare':prepare,'run':run}[sys.argv[1]]()
