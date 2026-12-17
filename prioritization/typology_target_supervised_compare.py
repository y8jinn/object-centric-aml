#!/usr/bin/env python3
"""Post-exposure HI-Small supervised comparisons of frozen label targets."""
import hashlib,json,runpy,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
R=Path(__file__).resolve().parents[1]; O=R/'outputs/amlworld_typology_target_supervised_v1'
I=R/'outputs/amlworld_ocpm_ablation_v2_inputs_v1';F=R/'outputs/amlworld_ocpm_rich_v3_development_results_v1';U=R/'outputs/amlworld_unified_account_feasibility_audit_v1';B=R/'outputs/amlworld_fanin_documented_pattern_rank_audit_v2';CY=R/'outputs/amlworld_cycle_role_object_variant_development_v1';S=R/'outputs/amlworld_cycle_documented_population_v1';CF=R/'outputs/amlworld_cycle_crosslength_process_development_v1';CC=R/'outputs/amlworld_cycle_documented_generalized_context_v1';G=R/'outputs/amlworld_gfp_account_safe_v1/account_gfp.parquet';CFG=R/'config/cycle_5hop_context_protocol_v1.json'
PATHS=[Path(__file__),R/'src/gfp_account_projection_baseline.py',R/'src/evaluate_bc_detection.py',R/'src/cycle_role_object_variant.py',I/'ROW_KEYS.parquet',I/'FEATURE_SETS.json',I/'MODEL_FEATURES_888.parquet',I/'ABLATION_CONTRACT.json',F/'MODEL_FEATURES_970.parquet',F/'FROZEN_INPUTS.json',F/'FROZEN_INPUTS_SHA256.txt',U/'UNIFIED_ACCOUNT_LABELS_EVALUATOR_ONLY.parquet',U/'OUTPUT_SHA256.json',B/'FANIN_PATTERN_BLOCKS.parquet',B/'SHA256.json',CY/'OOF_PAIRED.parquet',CY/'CONTRACT.json',CY/'SHA256.json',CY/'VALIDATION.json',S/'SPLITS.parquet',S/'SHA256.json',CF/'PROCESS_FEATURES.parquet',CF/'VALIDATION.json',CC/'CONTEXT.parquet',CC/'SHA256.json',G,CFG]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(path,x):path.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def main_data():
 verify()
 keys=pd.read_parquet(I/'ROW_KEYS.parquet'); fd=pd.read_parquet(F/'MODEL_FEATURES_970.parquet'); frozen=json.loads((F/'FROZEN_INPUTS.json').read_text()); fs=json.loads((I/'FEATURE_SETS.json').read_text())['arms']
 assert len(keys)==len(fd)==60663 and keys.account_id.is_unique and keys.row_index.tolist()==list(range(60663));assert list(fd.columns)==frozen['features'] and sha(F/'MODEL_FEATURES_970.parquet')==frozen['features_sha256'] and sha(I/'ROW_KEYS.parquet')==frozen['row_keys_sha256'];assert len(fs['GFP'])==860 and len(fs['M0'])==870 and len(fd.columns)==970 and list(fd.columns[:888])==fs['M3_v2'] and list(fd.columns[:870])==fs['M0'] and list(fd.columns[:860])==fs['GFP'];assert not np.isinf(fd.to_numpy(dtype=np.float32)).any()
 gen=pd.read_parquet(U/'UNIFIED_ACCOUNT_LABELS_EVALUATOR_ONLY.parquet')[['account_id','label']].rename(columns={'label':'general'});assert gen.account_id.is_unique
 fan=keys.merge(gen,on='account_id',validate='one_to_one',how='left');assert fan.general.notna().all() and int(fan.general.sum())==2228
 blocks=pd.read_parquet(B/'FANIN_PATTERN_BLOCKS.parquet');assert blocks.valid_fanin_center.all() and blocks.all_exact_unique.all();full=set(blocks.loc[blocks.fully_within_window,'center']);partial=set(blocks.loc[blocks.partially_in_window,'center'])-full
 fan['pattern']=pd.array([1 if a in full else pd.NA if a in partial else 0 for a in fan.account_id],dtype='Int64');assert fan.pattern.sum()==31 and fan.pattern.isna().sum()==4
 cyc=runpy.run_path(str(R/'src/cycle_role_object_variant.py')); data,ref,cn,gc=cyc['get_data'](); data=data.merge(gen,on='account_id',how='left',validate='one_to_one');assert len(data)==565 and data.general.notna().all() and int(data.general.sum())==94 and int(data.label.sum())==40;features=cyc['FEATURES'];assert len(features)==12 and features==json.loads((CY/'CONTRACT.json').read_text())['feature_set']
 old=pd.read_parquet(CY/'OOF_PAIRED.parquet').sort_values('account_id').reset_index(drop=True);assert data.account_id.equals(old.account_id) and data.label.equals(old.label) and data.fold.equals(old.fold) and data.strong_group.equals(old.strong_group)
 return fan,fd,fs,data,old,cn,gc,features
def verify():
 assert sha(F/'FROZEN_INPUTS.json')==(F/'FROZEN_INPUTS_SHA256.txt').read_text().strip()
 for folder,names in [(U,['UNIFIED_ACCOUNT_LABELS_EVALUATOR_ONLY.parquet']),(B,['FANIN_PATTERN_BLOCKS.parquet']),(CY,['OOF_PAIRED.parquet','CONTRACT.json']),(S,['SPLITS.parquet']),(CC,['CONTEXT.parquet'])]:
  h=json.loads((folder/('OUTPUT_SHA256.json' if folder==U else 'SHA256.json')).read_text())
  for n in names:assert sha(folder/n)==h[n],str(folder/n)
 assert json.loads((CY/'VALIDATION.json').read_text())['status']=='PASS';assert json.loads((CF/'VALIDATION.json').read_text())['all_checks_pass']
def prepare():
 assert not O.exists();fan,fd,fs,data,old,cn,gc,features=main_data();O.mkdir(mode=0o700)
 armsets={'fanin':{'G':fs['GFP'],'G_A':fs['M0'],'G_A_P':list(fd.columns)},'cycle':{'G':gc,'G_A':gc+cn,'G_A_P':gc+cn+features}}
 for scope,expected in [('fanin',[860,870,970]),('cycle',[860,871,883])]:
  assert [len(v) for v in armsets[scope].values()]==expected
  for cols in armsets[scope].values():assert len(set(cols))==len(cols) and not any(x.lower() in {'label','general','pattern','account_id','candidate_id','fold','group_id','strong_group','is_laundering'} for x in cols)
 targets={'FANIN_CANDIDATES_GENERAL':(fan,'general','validation_fold','group_id',3033),'FANIN_CANDIDATES_PATTERN_CENTER':(fan,'pattern','validation_fold','group_id',3033),'CYCLE_CANDIDATES_GENERAL':(data,'general','fold','strong_group',28),'CYCLE_CANDIDATES_PATTERN':(data,'label','fold','strong_group',28)}
 statuses={};foldrows=[];labels=[]
 for name,(frame,target,fold,group,k) in targets.items():
  known=frame[frame[target].notna()].copy();counts=[]
  for f in sorted(known[fold].unique()):
   tr=known[known[fold]!=f];v=known[known[fold]==f];assert set(tr[group]).isdisjoint(v[group]);tp=int(tr[target].sum());vp=int(v[target].sum());ok=min(tp,len(tr)-tp,vp,len(v)-vp)>0
   x={'target':name,'fold':int(f),'train_n':len(tr),'train_positive':tp,'train_negative':len(tr)-tp,'validation_n':len(v),'validation_positive':vp,'validation_negative':len(v)-vp,'train_positive_groups':int(tr.loc[tr[target].eq(1),group].nunique()),'validation_positive_groups':int(v.loc[v[target].eq(1),group].nunique()),'group_overlap':0,'valid':ok};counts.append(x);foldrows.append(x)
  groupcounts=known[known[target].eq(1)].groupby(group).size().sort_values(ascending=False)
  statuses[name]={'candidates':len(frame),'eligible':len(known),'unknown':int(frame[target].isna().sum()),'positive':int(known[target].sum()),'negative':len(known)-int(known[target].sum()),'positive_groups':len(groupcounts),'largest_positive_group':int(groupcounts.iloc[0]) if len(groupcounts) else 0,'largest_group_n':int(known.groupby(group).size().max()),'folds':len(counts),'folds_valid':all(x['valid'] for x in counts),'K':k,'action':'REUSE_FROZEN' if name=='CYCLE_CANDIDATES_PATTERN' else ('TRAIN' if all(x['valid'] for x in counts) else 'HOLD')}
  a=frame[['account_id',fold,group,target]].copy();a.columns=['account_id','fold','group_id','label'];a['target']=name;labels.append(a)
 pd.concat(labels).to_parquet(O/'TARGET_LABELS_AND_FOLDS.parquet',index=False);pd.DataFrame(foldrows).to_csv(O/'FOLD_CLASS_COUNTS.csv',index=False);save(O/'FEATURE_SETS.json',armsets);save(O/'PREFLIGHT.json',statuses)
 contract={'status':'EXPLORATORY_DEVELOPMENT_REPEATED_EXPOSURE','targets':'frozen user request, same existing candidate groups/folds, 4 unknown center cases excluded for pattern only','fanin_missing':'original native XGBoost NaN','cycle_missing':'original GFP fixed zero, extras training-fold median with all-missing zero fallback','factory':'src/gfp_account_projection_baseline.py make_gfp_booster; 200 trees, max_depth=6, learning_rate=.1, n_jobs=8; seed=20260807+fold; scale_pos_weight=train fold negatives/positives','K':'Fan-in 3033; Cycle 28, on known labels only','task_D':'reuse existing GFP, CONTEXT, ROLE_OBJECT_VARIANT_12 OOF; verify account ID, label, fold, group, source hashes, feature list and validation','no_further_feature_selection':True,'label_or_id_in_features':False,'no_api':True,'sources':{str(p.relative_to(R)):sha(p) for p in PATHS},'outputs_pretrain':{p.name:sha(p) for p in O.iterdir() if p.is_file()}}
 save(O/'CONTRACT.json',contract);save(O/'CONTRACT_SHA256.json',{'CONTRACT.json':sha(O/'CONTRACT.json')});print(json.dumps(statuses,ensure_ascii=False,indent=2),flush=True)
def assert_frozen():
 d=json.loads((O/'CONTRACT.json').read_text());assert sha(O/'CONTRACT.json')==json.loads((O/'CONTRACT_SHA256.json').read_text())['CONTRACT.json']
 for p,h in d['sources'].items():assert sha(R/p)==h,p
 for p,h in d['outputs_pretrain'].items():assert sha(O/p)==h,p
 return d
def fit_all():
 assert_frozen();fan,fd,fs,data,old,cn,gc,feat=main_data();arm=json.loads((O/'FEATURE_SETS.json').read_text());pre=json.loads((O/'PREFLIGHT.json').read_text());factory=runpy.run_path(str(R/'src/gfp_account_projection_baseline.py'))['make_gfp_booster'];prep=runpy.run_path(str(R/'src/evaluate_bc_detection.py'))['features'];import xgboost
 assert xgboost.__version__=='3.2.0'; tasks=['FANIN_CANDIDATES_GENERAL','FANIN_CANDIDATES_PATTERN_CENTER','CYCLE_CANDIDATES_GENERAL']
 for task in tasks:
  if pre[task]['action']!='TRAIN': print('HOLD',task,flush=True);continue
  target='general' if task.endswith('GENERAL') else 'pattern';isc=task.startswith('CYCLE');base=data if isc else fan; targetdir=O/task;targetdir.mkdir(exist_ok=True);columns=arm['cycle' if isc else 'fanin'];foldcol='fold' if isc else 'validation_fold';known=base[target].notna().to_numpy();order=np.argsort(base.loc[known,'account_id'].to_numpy(str),kind='stable');index=np.flatnonzero(known)[order];tab=base.iloc[index].reset_index(drop=True);y=tab[target].astype(int).to_numpy();folds=tab[foldcol].to_numpy(int);grp=tab['strong_group' if isc else 'group_id'].astype(str).to_numpy(); ids=tab.account_id.to_numpy(str)
  matrix=None if isc else fd.iloc[index].to_numpy(dtype=np.float32)
  for fold in sorted(np.unique(folds)):
   tr=folds!=fold;va=~tr;assert len(set(grp[tr])&set(grp[va]))==0 and len(set(y[tr]))==len(set(y[va]))==2
   for model,cols in columns.items():
    mf=targetdir/f'{model}_fold{fold}.json';pf=targetdir/f'{model}_fold{fold}_pred.npy';meta=targetdir/f'{model}_fold{fold}_run.json'
    if mf.exists() or pf.exists() or meta.exists():
     assert mf.exists() and pf.exists() and meta.exists();d=json.loads(meta.read_text());assert sha(mf)==d['model_sha256'] and sha(pf)==d['prediction_sha256'];print('REUSE_CHECKPOINT',task,model,int(fold),flush=True);continue
    if isc:
     extras=[] if model=='G' else (cn if model=='G_A' else cn+feat);X,V=prep(tab.loc[tr],tab.loc[va],extras,gc,bool(extras));assert list(X.columns)==cols and list(V.columns)==cols
    else:X=matrix[tr,:len(cols)];V=matrix[va,:len(cols)]
    mod,spec=factory('xgboost',20260807+int(fold),y[tr]);start=time.monotonic();mod.fit(X,y[tr]);p=mod.predict_proba(V)[:,1];assert np.isfinite(p).all() and len(p)==va.sum();booster=mod.get_booster();num_split=sum(1 for tree in booster.get_dump(dump_format='json') if '"split"' in tree);assert num_split>0
    booster.save_model(str(mf));np.save(pf,p,allow_pickle=False);m={'train':int(tr.sum()),'validation':int(va.sum()),'train_positive':int(y[tr].sum()),'valid_positive':int(y[va].sum()),'seed':20260807+int(fold),'scale_pos_weight':float((len(y[tr])-int(y[tr].sum()))/int(y[tr].sum())),'features':len(cols),'nontrivial_trees':num_split,'score_min':float(p.min()),'score_max':float(p.max()),'score_unique':int(len(np.unique(p))),'seconds':round(time.monotonic()-start,2),'model_sha256':sha(mf),'prediction_sha256':sha(pf),'spec':spec};save(meta,m);print('FIT',task,model,int(fold),'seconds',m['seconds'],flush=True)
def metrics():
 assert_frozen();status=json.loads((O/'PREFLIGHT.json').read_text());labels=pd.read_parquet(O/'TARGET_LABELS_AND_FOLDS.parquet');existing=pd.read_parquet(CY/'OOF_PAIRED.parquet');allmetrics=[];allfold=[];allchange=[];allscore=[]
 for task,info in status.items():
  if info['action']=='HOLD':continue
  df=labels[(labels.target==task)&labels.label.notna()].sort_values('account_id').reset_index(drop=True);ids=df.account_id.to_numpy(str);y=df.label.to_numpy(int);folds=df.fold.to_numpy(int);group=df.group_id.to_numpy(str);k=info['K'];scores={}
  if info['action']=='REUSE_FROZEN':
   d=df.merge(existing[['account_id','label','fold','strong_group','GFP','CONTEXT','ROLE_OBJECT_VARIANT_12']],on='account_id',validate='one_to_one',suffixes=('','_old'));assert (d.label==d.label_old).all() and (d.fold==d.fold_old).all() and (d.group_id==d.strong_group).all();scores={'G':d.GFP.to_numpy(),'G_A':d.CONTEXT.to_numpy(),'G_A_P':d.ROLE_OBJECT_VARIANT_12.to_numpy()}
  else:
   for model in ['G','G_A','G_A_P']:
    pred=np.full(len(df),np.nan)
    for fold in sorted(set(folds)):
     d=O/task/f'{model}_fold{fold}_run.json';assert d.exists();z=json.loads(d.read_text());pf=O/task/f'{model}_fold{fold}_pred.npy';mf=O/task/f'{model}_fold{fold}.json';assert sha(pf)==z['prediction_sha256'] and sha(mf)==z['model_sha256'];pred[folds==fold]=np.load(pf,allow_pickle=False)
    scores[model]=pred
  top={}
  for model,score in scores.items():
   assert np.isfinite(score).all();order=np.lexsort((ids,-score));rank=np.empty(len(y),int);rank[order]=np.arange(1,len(y)+1);top[model]=rank<=k;hit=int(y[top[model]].sum());allmetrics.append({'target':task,'model':model,'source':info['action'],'n':len(y),'positive':int(y.sum()),'negative':int(len(y)-y.sum()),'unknown':info['unknown'],'folds':info['folds'],'features':{'G':860,'G_A':871 if task.startswith('CYCLE') else 870,'G_A_P':883 if task.startswith('CYCLE') else 970}[model],'AP':float(average_precision_score(y,score)),'AUROC':float(roc_auc_score(y,score)),'K':k,'positive_at_K':hit,'precision_at_K':hit/k,'recall_at_K':hit/int(y.sum())});allscore.append(pd.DataFrame({'target':task,'model':model,'account_id':ids,'fold':folds,'group_id':group,'label':y,'score':score,'rank':rank,'top_k':rank<=k}))
   for f in sorted(set(folds)):
    v=folds==f;allfold.append({'target':task,'model':model,'fold':int(f),'n':int(v.sum()),'positive':int(y[v].sum()),'negative':int(v.sum()-y[v].sum()),'AP':float(average_precision_score(y[v],score[v])),'AUROC':float(roc_auc_score(y[v],score[v]))})
  for a,b in [('G','G_A'),('G_A','G_A_P')]:
   new=top[b]&~top[a];lost=top[a]&~top[b];np_=int(y[new].sum());lp=int(y[lost].sum());rec={'target':task,'comparison':a+' → '+b,'new_accounts':int(new.sum()),'new_positive':np_,'lost_positive':lp,'net_positive':np_-lp,'new_positive_groups':int(len(set(group[new&(y==1)]))),'lost_positive_groups':int(len(set(group[lost&(y==1)])))};allchange.append(rec)
   changes=pd.DataFrame({'account_id':ids,'fold':folds,'group_id':group,'label':y,'change':np.where(new,'ADDED',np.where(lost,'REMOVED','UNCHANGED'))});changes=changes[changes.change!='UNCHANGED'];changes.to_csv(O/(task+'_'+a+'_TO_'+b+'_CHANGES.csv'),index=False)
 pd.DataFrame(allmetrics).to_csv(O/'METRICS.csv',index=False);pd.DataFrame(allfold).to_csv(O/'FOLD_METRICS.csv',index=False);pd.DataFrame(allchange).to_csv(O/'TOPK_COMPARISONS.csv',index=False);pd.concat(allscore,ignore_index=True).to_parquet(O/'OOF_ALL_TARGETS.parquet',index=False);save(O/'VALIDATION.json',{'source_hashes':'PASS','features_and_no_ids':'PASS','same_population_fold_per_target':'PASS','frozen_group_disjoint':'PASS','known_label_metrics_only':'PASS','old_cycle_result_reuse':'PASS','note':'Same Group does not establish independent graph or scenario. Outcomes repeatedly exposed.','api_calls':0});save(O/'OUTPUT_SHA256.json',{str(p.relative_to(O)):sha(p) for p in sorted(O.rglob('*')) if p.is_file() and p.name!='OUTPUT_SHA256.json'});print(pd.DataFrame(allmetrics).to_string(index=False),flush=True);print(pd.DataFrame(allchange).to_string(index=False),flush=True)
if __name__=='__main__':
 if sys.argv[1:]==['prepare']:prepare()
 elif sys.argv[1:]==['train']:fit_all()
 elif sys.argv[1:]==['metrics']:metrics()
 else:raise SystemExit('Usage: prepare | train | metrics')
