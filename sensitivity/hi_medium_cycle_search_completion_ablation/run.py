#!/usr/bin/env python3
"""Run the named sensitivity comparison on the saved study inputs."""
from pathlib import Path
import hashlib,json,runpy,time,gc
import duckdb,numpy as np,pandas as pd,xgboost as xgb
from sklearn.metrics import average_precision_score,roc_auc_score
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent;B=R/'outputs/amlworld_hi_medium_validation_v1';OLD=B/'18_typology_models/cycle';SRC=B/'train_typology.py';F=R/'outputs/amlworld_typology_target_supervised_v1/FEATURE_SETS.json';PREP=R/'src/evaluate_bc_detection.py';FACT=R/'src/gfp_account_projection_baseline.py';S=B/'08_splits/SPLITS.parquet';G=B/'09_account_gfp/account_gfp.parquet';C=B/'11_cycle_context/CONTEXT.parquet';P=B/'12_cycle_process12/PROCESS_FEATURES.parquet';A=B/'12_cycle_process12/SEARCH_AUDIT.parquet';SEED=20260807

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for z in iter(lambda:f.read(8388608),b''):h.update(z)
 return h.hexdigest()
def save(p,o):p.write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def prepare():
 assert not (O/'CONTRACT.json').exists();original=json.loads((F).read_text())['cycle'];assert [len(original[x]) for x in ['G','G_A','G_A_P']]==[860,871,883];status='cyx_search_complete';assert original['G_A_P'][871]==status and status not in original['G_A'];features={'G_C':original['G_A'],'G_C_STATUS':original['G_A']+[status],'G_C_P_NO_STATUS':[x for x in original['G_A_P'] if x!=status],'G_C_P':original['G_A_P']};assert [len(v) for v in features.values()]==[871,872,882,883] and all(len(v)==len(set(v)) for v in features.values())
 split=pd.read_parquet(S);s=split[split.task.eq('CYCLE_PATTERN')].sort_values('account_id').reset_index(drop=True);assert len(s)==7728 and int(s.label.sum())==209 and s.account_id.is_unique and set(s.fold)=={1,2,3,4};assert (s.groupby('group_id').fold.nunique()<=1).all();base=pd.read_parquet(OLD/'OOF_SCORES.parquet');
 for old in ['G_A','G_A_P']:
  q=base[base.model.eq(old)].sort_values('account_id').reset_index(drop=True);assert len(q)==len(s) and q.account_id.equals(s.account_id) and q.label.equals(s.label) and np.array_equal(q.fold.to_numpy(),s.fold.to_numpy()) and q.group_id.equals(s.group_id)
 gn=original['G'];extra=original['G_A_P'][860:];db=duckdb.connect();db.execute('SET threads=2');db.execute("SET memory_limit='12GB'");db.register('desired',s[['account_id']]);quoted=','.join('g."'+x.replace('"','""')+'"' for x in gn);g=db.execute(f'SELECT g.account_id,{quoted} FROM read_parquet(?) g JOIN desired d USING(account_id)',[str(G)]).df();db.close();assert len(g)==len(s) and g.account_id.is_unique
 ctx=pd.read_parquet(C);ctx=ctx[ctx.hop.eq(3)];proc=pd.read_parquet(P);cn=original['G_A'][860:];pn=original['G_A_P'][871:];assert ctx.account_id.is_unique and proc.account_id.is_unique;d=s.merge(g,on='account_id',validate='one_to_one').merge(ctx[['account_id']+cn],on='account_id',validate='one_to_one').merge(proc[['account_id']+pn],on='account_id',validate='one_to_one');assert d.account_id.equals(s.account_id) and list(d.columns).count(status)==1;d.to_parquet(O/'INPUT_FEATURES.parquet',index=False)
 sources=[SRC,F,PREP,FACT,S,G,C,P,A,OLD/'CONTRACT.json',OLD/'OOF_SCORES.parquet',OLD/'METRICS.csv']+[OLD/f'CYCLE_PATTERN/{arm}_fold{i}.json' for arm in ['G_A','G_A_P'] for i in range(1,5)]
 contract={'status':'FROZEN_BEFORE_ABLATION_TRAINING','task':'HI-Medium documented Cycle pattern, retrospective original 3-hop candidate 4-fold; 7728 eligible, 209 positive','fixed_K':386,'seed_per_fold':'20260807+fold; original XGBoost factory, class weights from train fold only','feature_sets':features,'new_fit':['G_C_STATUS','G_C_P_NO_STATUS'],'reused_oof':{'G_C':'original G_A','G_C_P':'original G_A_P'},'primary_comparisons':['G_C_STATUS minus G_C','G_C_P_NO_STATUS minus G_C','G_C_P minus G_C_P_NO_STATUS','G_C_P minus G_C'],'same_preprocessing':'src/121 features: GFP inf/NaN→0; extras train-fold median; all missing→0','same_cv_and_training_accounts':True,'bootstrap':'group_id paired percentile, 2000 replicates seed 20261205, fixed K; conditional OOF','limitations':['post-hoc development analysis','only complete flag removed; other process features, nulls, imputation and lower bounds can encode search cap','global graph/shared TX and original temporal availability retained','49 positive groups, no independent simulation or human ground truth'],'input_sha256':{str(p.relative_to(R)):sha(p) for p in sources},'input_table_sha256':sha(O/'INPUT_FEATURES.parquet'),'runner_sha256':sha(Path(__file__)),'no_paid_api':True,'no_new_features':True};save(O/'CONTRACT.json',contract);print('FROZEN',[(k,len(v)) for k,v in features.items()],flush=True)
def run():
 c=json.loads((O/'CONTRACT.json').read_text());assert c['runner_sha256']==sha(Path(__file__)) and c['input_table_sha256']==sha(O/'INPUT_FEATURES.parquet')
 for p,h in c['input_sha256'].items():assert sha(R/p)==h,p
 assert xgb.__version__=='3.2.0';d=pd.read_parquet(O/'INPUT_FEATURES.parquet');old=pd.read_parquet(OLD/'OOF_SCORES.parquet');fs=c['feature_sets'];gn=fs['G_C'][:860];prep=runpy.run_path(str(PREP))['features'];factory=runpy.run_path(str(FACT))['make_gfp_booster'];y=d.label.to_numpy(int);fold=d.fold.to_numpy(int);ids=d.account_id.to_numpy(str);groups=d.group_id.to_numpy(str);scores={};replay=[]
 for name,oldarm in [('G_C','G_A'),('G_C_P','G_A_P')]:
  o=old[old.model.eq(oldarm)].sort_values('account_id').reset_index(drop=True);assert o.account_id.equals(d.account_id);score=o.score.to_numpy();scores[name]=score
  for f in range(1,5):
   tr=fold!=f;va=~tr;cols=fs[name];_,V=prep(d.loc[tr],d.loc[va],cols[860:],gn,True);b=xgb.Booster();b.load_model(OLD/f'CYCLE_PATTERN/{oldarm}_fold{f}.json');x=b.predict(xgb.DMatrix(V,feature_names=list(V.columns)));err=float(np.max(np.abs(x-score[va])));assert err<=1e-6,(name,f,err);replay.append({'model':name,'fold':f,'max_abs_delta':err})
 print('ORIGINAL PREPROCESS AND MODEL REPLAY PASS',flush=True)
 for name in c['new_fit']:
  score=np.full(len(d),np.nan);cols=fs[name]
  for f in range(1,5):
   tr=fold!=f;va=~tr;assert not set(groups[tr])&set(groups[va]) and set(y[tr])==set(y[va])=={0,1};X,V=prep(d.loc[tr],d.loc[va],cols[860:],gn,True);assert list(X)==cols and list(V)==cols;mod,spec=factory('xgboost',SEED+f,y[tr]);t=time.monotonic();mod.fit(X,y[tr]);pred=mod.predict_proba(V)[:,1];assert np.isfinite(pred).all();score[va]=pred;mp=O/f'MODEL_{name}_F{f}.json';pp=O/f'PRED_{name}_F{f}.npy';assert not mp.exists() and not pp.exists();mod.get_booster().save_model(str(mp));np.save(pp,pred,allow_pickle=False);booster=xgb.Booster();booster.load_model(mp);p2=booster.predict(xgb.DMatrix(V,feature_names=list(V.columns)));delta=float(np.max(np.abs(pred-p2)));assert delta<=1e-6;save(O/f'RUN_{name}_F{f}.json',{'model':name,'fold':f,'train_n':int(tr.sum()),'train_positive':int(y[tr].sum()),'test_n':int(va.sum()),'test_positive':int(y[va].sum()),'width':len(cols),'seed':SEED+f,'seconds':round(time.monotonic()-t,2),'replay_max_abs_delta':delta,'model_sha256':sha(mp),'pred_sha256':sha(pp),'spec':spec});print('FIT',name,f,flush=True);del X,V,mod,booster;gc.collect()
  assert np.isfinite(score).all();scores[name]=score
 audit=pd.read_parquet(A,columns=['account_id','original_search_complete']);out=d[['account_id','label','fold','group_id']].merge(audit,on='account_id',validate='one_to_one');assert len(out)==len(d) and out.account_id.equals(d.account_id);metrics=[];foldrows=[];ranks={}; k=386
 for name in fs:
  s=scores[name];rank=np.empty(len(y),int);rank[np.lexsort((ids,-s))]=np.arange(1,len(y)+1);ranks[name]=rank;out['score_'+name]=s;out['rank_'+name]=rank;hit=int(y[rank<=k].sum());metrics.append({'model':name,'n':len(y),'positives':int(y.sum()),'AP':float(average_precision_score(y,s)),'AUROC':float(roc_auc_score(y,s)),'K':k,'precision':hit/k,'recall':hit/int(y.sum()),'positives_at_K':hit})
  for f in range(1,5):
   v=fold==f;foldrows.append({'model':name,'fold':f,'n':int(v.sum()),'positive':int(y[v].sum()),'AP':float(average_precision_score(y[v],s[v])),'AUROC':float(roc_auc_score(y[v],s[v]))})
 comparisons=[('G_C','G_C_STATUS'),('G_C','G_C_P_NO_STATUS'),('G_C_P_NO_STATUS','G_C_P'),('G_C','G_C_P')];changes=[]
 for a,b in comparisons:
  aa=ranks[a]<=k;bb=ranks[b]<=k;new=int(y[bb&~aa].sum());lost=int(y[aa&~bb].sum());changes.append({'comparison':b+' - '+a,'new_positive':new,'lost_positive':lost,'net_positive':new-lost})
 out.to_parquet(O/'OOF_SCORES.parquet',index=False);pd.DataFrame(metrics).to_csv(O/'METRICS.csv',index=False);pd.DataFrame(foldrows).to_csv(O/'FOLD_METRICS.csv',index=False);pd.DataFrame(changes).to_csv(O/'TOPK_CHANGES.csv',index=False)
 save(O/'VALIDATION.json',{'status':'PASS','original_sources_unchanged':all(sha(R/p)==h for p,h in c['input_sha256'].items()),'original_model_replay':replay,'new_models_reload_verified':8,'identical_accounts_labels_fold_group':True,'original_preprocessing':True,'no_original_model_retrained':True,'notes':c['limitations']});print('METRICS\n'+pd.DataFrame(metrics).to_string(index=False)+'\nCHANGES\n'+pd.DataFrame(changes).to_string(index=False),flush=True)
if __name__=='__main__':
 import sys
 {'prepare':prepare,'run':run}[sys.argv[1]]()
