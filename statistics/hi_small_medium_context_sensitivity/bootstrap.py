#!/usr/bin/env python3
"""Resample paired study outcomes using the frozen sensitivity design."""
import hashlib,json,os,struct,subprocess,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent;SEED=20261205
small=R/'outputs/amlworld_typology_target_supervised_v1/OOF_ALL_TARGETS.parquet';sf=R/'outputs/amlworld_overall_conditional_modules_v1/OOF_SCORES.parquet';mf=R/'outputs/amlworld_hi_medium_validation_v1/13_overall_models/OOF_AVAILABLE_ARMS.parquet';med=R/'outputs/amlworld_hi_medium_validation_v1/18_typology_models';sp=R/'outputs/amlworld_overall_purge_sensitivity_v1/OOF_SCORES.parquet';st=R/'outputs/amlworld_hi_small_time_purge_sensitivity_v1/OOF_SCORES.parquet';mt=R/'outputs/amlworld_hi_medium_time_purge_sensitivity_v1/OOF_SCORES.parquet'
paths=[small,sf,mf,med/'fanin/OOF_SCORES.parquet',med/'cycle/OOF_SCORES.parquet',sp,st,mt]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def atomic(p,x):
 fd=os.open(p,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
 with os.fdopen(fd,'w') as f:json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def prep_contract():
 assert all(p.exists() for p in paths);source={str(p.relative_to(R)):sha(p) for p in paths};expected=json.loads((small.parent/'OUTPUT_SHA256.json').read_text())['OOF_ALL_TARGETS.parquet'];assert source[str(small.relative_to(R))]==expected
 c={'scope':'HI-Small and HI-Medium, Overall and documented Pattern Fan-in/Cycle; frozen OOF and original group folds; no refit','comparisons':['G+C minus G; Overall M2 minus M0 includes 2 applicability indicators','G+C+P minus G','Overall M2 minus M1 for Context conditional on same applicability flags'],'original_fixed_K':{'small_overall':19810,'small_fanin':3033,'small_cycle':28,'medium_overall':83563,'medium_fanin':16533,'medium_cycle':386},'bootstrap':'2,000 nonstratified paired account-group resamples for six original OOF datasets, 1,000 for existing Overall time/purge sensitivities; no model retrain; percentile 2.5/97.5; fixed original K; sample groups with replacement preserving within-group observations','random':'C++ mt19937_64 seeded splitmix64(20261205+replicate), deterministic for compiler/libstdc++; paired across arms; distinct from older numpy sequences','metrics':'AP sklearn noninterpolated weighted same-score grouping; Top-K sorted descending score then account_id asc, cluster copies count; precision difference=hits/K','sensitivity':'reuse existing M0/M2/M3 Overall time-reduced and/or direct-TX+witness purged OOF; M2 includes two applicability flags, not pure 21-feature Context effect; source restrictions and target populations unchanged','time_limits':'post-hoc tail account exclusions and masking four raw absolute time features; original full-period features remain; not prospective or independent','purge_limits':'stored direct endpoint and witness only, changes training size/classes, indirect/full graph lineage and warm-up remain','no_process_removal_model':'G+P not learned, cannot identify Context effect conditional on Process','seed':SEED,'source_sha256':source,'code_sha256':{'bootstrap.py':sha(O/'bootstrap.py'),'bootstrap.cpp':sha(O/'bootstrap.cpp')},'no_new_models':True,'no_paid_api':True}
 atomic(O/'CONTRACT.json',c);print('CONTRACT_FROZEN',len(paths),flush=True)
def check():
 c=json.loads((O/'CONTRACT.json').read_text());
 for path,h in c['source_sha256'].items():assert sha(R/path)==h,path
 for path,h in c['code_sha256'].items():assert sha(O/path)==h,path
 return c
def pivot(path,typ,target):
 d=pd.read_parquet(path);targetcol='target' if 'target' in d else 'task';d=d[d[targetcol].eq(target)].copy();assert set(d.model)=={'G','G_A','G_A_P'} and not d.duplicated(['account_id','model']).any();assert (d.groupby('account_id')[['group_id','fold','label']].nunique()==1).all().all();w=d.pivot(index=['account_id','group_id','fold','label'],columns='model',values='score').reset_index();w.columns.name=None;return w.rename(columns={'G':'G','G_A':'C','G_A_P':'FULL'})
def wide(path,group,prefix='',models=('M0','M2','M3')):
 cols=['account_id','label','fold',group]+[prefix+'score_'+x for x in models];d=pd.read_parquet(path,columns=cols);d=d.rename(columns={group:'group_id',**{prefix+'score_'+v:('G' if v=='M0' else 'IND' if v=='M1' else 'C' if v=='M2' else 'FULL') for v in models}});return d
def medium_restricted(cond):
 import duckdb
 con=duckdb.connect();con.execute("SET threads=2");d=con.execute('SELECT account_id,label,fold,group_id,score_M0 AS G,score_M2 AS C,score_M3 AS FULL FROM read_parquet(?) WHERE condition=?',[str(mt),cond]).df();con.close();return d
def data_for(name):
 if name=='small_fanin':return pivot(small,'fanin','FANIN_CANDIDATES_PATTERN_CENTER'),3033,2000
 if name=='small_cycle':return pivot(small,'cycle','CYCLE_CANDIDATES_PATTERN'),28,2000
 if name=='medium_fanin':return pivot(med/'fanin/OOF_SCORES.parquet','fanin','FANIN_PATTERN'),16533,2000
 if name=='medium_cycle':return pivot(med/'cycle/OOF_SCORES.parquet','cycle','CYCLE_PATTERN'),386,2000
 if name=='small_overall':return wide(sf,'overall_group',models=('M0','M1','M2','M3')),19810,2000
 if name=='medium_overall':return wide(mf,'group_id',models=('M0','M1','M2','M3')),83563,2000
 if name in ('small_direct','small_group'):
  pref='endpoint_witness_keep_' if name=='small_direct' else 'group_witness_keep_';d=pd.read_parquet(sp,columns=['account_id','label','fold','overall_group']+[pref+x for x in ('M0','M2','M3')]);return d.rename(columns={'overall_group':'group_id',pref+'M0':'G',pref+'M2':'C',pref+'M3':'FULL'}),19810,1000
 if name in ('small_time','small_time_direct'):
  pref='TIME_REDUCED_' if name=='small_time' else 'TIME_REDUCED_PLUS_DIRECT_PURGE_';return wide(st,'overall_group',pref),19810,1000
 if name in ('medium_time','medium_direct','medium_time_direct'):
  cond={'medium_time':'TIME_REDUCED','medium_direct':'DIRECT_WITNESS_PURGE','medium_time_direct':'TIME_REDUCED_PLUS_DIRECT_WITNESS_PURGE'}[name];return medium_restricted(cond),83563,1000
 raise ValueError(name)
def go(name):
 c=check();z,k,reps=data_for(name);z=z.sort_values('account_id').reset_index(drop=True);assert z.account_id.is_unique and z[['account_id','group_id','fold','label']].notna().all().all();assert set(z.label.unique())=={0,1} and z.groupby('group_id').fold.nunique().max()==1
 models=['G']+(['IND'] if 'IND'in z else [])+['C','FULL'];assert np.isfinite(z[models].to_numpy()).all();n=len(z);groups,uni=pd.factorize(z.group_id,sort=True);assert (groups>=0).all();ng=len(uni);y=z.label.to_numpy(np.uint8);ids=z.account_id.to_numpy(str);datafile=O/(name+'.bin');outfile=O/(name+'_samples.csv');result=O/(name+'_summary.json');assert not result.exists();start=time.monotonic()
 with datafile.open('wb') as f:
  f.write(struct.pack('<IIIIIQ',n,ng,len(models),k,reps,SEED))
  for model in models:
   score=z[model].to_numpy(float);order=np.lexsort((ids,-score));ss=score[order];bounds=np.empty(n,np.uint8);bounds[:-1]=(ss[:-1]!=ss[1:]);bounds[-1]=1;f.write(groups[order].astype('<u4').tobytes());f.write(y[order].tobytes());f.write(bounds.tobytes())
 proc=subprocess.run([str(O/'bootstrap_bin'),str(datafile),str(outfile),'run'],check=True,capture_output=True,text=True,env={**os.environ,'OMP_NUM_THREADS':'4'});print(name,proc.stdout.strip(),flush=True)
 arr=np.loadtxt(outfile,delimiter=',');assert arr.shape==(reps+1,1+2*len(models));sample={m:arr[:,1+2*i:3+2*i] for i,m in enumerate(models)};base=[]
 for m in models:
  sc=z[m].to_numpy(float);ap=float(average_precision_score(y,sc));auc=float(roc_auc_score(y,sc));order=np.lexsort((ids,-sc));hits=int(y[order[:k]].sum());assert abs(ap-sample[m][0,0])<1e-10 and hits==sample[m][0,1],(name,m,ap,sample[m][0]);base.append({'model':m,'AP':ap,'AUROC':auc,'positive_at_K':hits,'precision_at_K':hits/k,'recall_at_K':hits/int(y.sum())})
 comparisons=[('G','C','context_plus_indicators_vs_G' if 'IND'in models else 'context_vs_G'),('G','FULL','full_vs_G')]+([('IND','C','context_given_indicators')] if 'IND'in models else []);summ=[]
 for a,b,label in comparisons:
  vals=sample[b]-sample[a];valid=np.isfinite(vals).all(axis=1);vv=vals[1:][valid[1:]];assert len(vv)>reps*.9
  ai=next(q for q in base if q['model']==a);bi=next(q for q in base if q['model']==b);ao=np.lexsort((ids,-z[a].to_numpy(float)));bo=np.lexsort((ids,-z[b].to_numpy(float)));aa=np.zeros(n,bool);bb=np.zeros(n,bool);aa[ao[:k]]=True;bb[bo[:k]]=True;new=int(y[bb&~aa].sum());lost=int(y[aa&~bb].sum());assert new-lost==bi['positive_at_K']-ai['positive_at_K']
  summ.append({'comparison':label,'base':a,'new':b,'delta_AP':float(vals[0,0]),'delta_AP_95CI':np.quantile(vv[:,0],[.025,.975]).tolist(),'delta_top_positive':int(vals[0,1]),'delta_top_positive_95CI':np.quantile(vv[:,1],[.025,.975]).tolist(),'new_positive':new,'lost_positive':lost,'valid_replicates':len(vv),'invalid_replicates':int(reps-len(vv))})
 obj={'condition':name,'N':n,'positive':int(y.sum()),'groups':ng,'positive_groups':int(pd.Series(groups[y==1]).nunique()),'folds':int(z.fold.nunique()),'K':k,'models':base,'comparisons':summ,'replicates_requested':reps,'seed':SEED,'sample_sha256':sha(outfile),'elapsed_seconds':round(time.monotonic()-start,2),'note':'fixed OOF cluster bootstrap, no refit, fixed original K, global graph dependence remains'};atomic(result,obj);datafile.unlink();print('DONE',json.dumps(obj),flush=True)
if __name__=='__main__':
 if sys.argv[1:] == ['prepare']:prep_contract()
 elif len(sys.argv)==2:go(sys.argv[1])
 else:raise SystemExit('prepare|scenario')
