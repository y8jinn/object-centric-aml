#!/usr/bin/env python3
"""Summarize paired uncertainty for the archived HI-Medium ranking results."""
from pathlib import Path
import hashlib,json,sys,time
import numpy as np,pandas as pd,xgboost as xgb
from sklearn.metrics import average_precision_score
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent;B=R/'outputs/amlworld_hi_medium_validation_v1'
PATHS={'fanin':B/'18_typology_models/fanin/OOF_SCORES.parquet','cycle':B/'18_typology_models/cycle/OOF_SCORES.parquet','overall':B/'13_overall_models/OOF_AVAILABLE_ARMS.parquet'}; SEARCH=B/'12_cycle_process12/SEARCH_AUDIT.parquet'
EXPECTED={'fanin':{'n':330652,'pos':274,'k':16533,'folds':5},'cycle':{'n':7728,'pos':209,'k':386,'folds':4},'overall':{'n':1671263,'pos':40528,'k':83563,'folds':5}}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(8388608),b''):h.update(c)
 return h.hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def prepare():
 assert not (O/'CONTRACT.json').exists();inputs={str(p.relative_to(R)):sha(p) for p in list(PATHS.values())+[SEARCH,B/'13_overall_models/INDEPENDENT_REPLAY.json',R/'outputs/amlworld_hi_medium_top3033_leakage_audit_v1/RAW_FULL_ROW_IDENTITY.json',R/'outputs/amlworld_hi_medium_top3033_leakage_audit_v1/ACCOUNT_AND_FOLD_AUDIT_V2.json']}
 save(O/'CONTRACT.json',{'status':'FROZEN_BEFORE_BOOTSTRAP','purpose':'original HI-Medium pooled OOF paired bootstrap for typology and Overall; no training','replicates':2000,'seed':20261205,'unit':'stored group_id sampled with replacement, equal group sampling; same weights for all models in a replicate','CI':'paired percentile 2.5%, 97.5%; fixed K and account-ID tie rule; AP handles equal scores as groups; repeated accounts represented by integer weights','comparisons':['G_A_P-G_A','G_A_P-G','G_A-G'],'K':'original frozen K per task including original candidate count prior to unknown exclusion','expected':EXPECTED,'limitations':['conditioned on fixed development OOF, groups and trained models','folds and groups may share physical TX and global network','not independent or temporal validation','bootstrap resampling does not estimate training or split uncertainty','Cycle positivity is concentrated in groups and incomplete-search subset'],'input_sha256':inputs,'runner_sha256':sha(Path(__file__))})
def load(task):
 x=pd.read_parquet(PATHS[task]);cfg=EXPECTED[task]
 if task=='overall':
  d=x[['account_id','group_id','fold','label','score_M0','score_M2','score_M3','rank_M0','rank_M2','rank_M3']].copy();cols={'G':('score_M0','rank_M0'),'G_A':('score_M2','rank_M2'),'G_A_P':('score_M3','rank_M3')}
 else:
  a={}
  for name in ['G','G_A','G_A_P']:
   z=x[x.model==name][['account_id','group_id','fold','label','score','rank']].sort_values('account_id').reset_index(drop=True);assert z.account_id.is_unique;a[name]=z
  d=a['G'][['account_id','group_id','fold','label']].copy();cols={}
  for name,z in a.items():
   assert z.account_id.equals(d.account_id) and z.group_id.equals(d.group_id) and z.fold.equals(d.fold) and z.label.equals(d.label);d['score_'+name]=z.score;d['rank_'+name]=z['rank'];cols[name]=('score_'+name,'rank_'+name)
 assert len(d)==cfg['n'] and int(d.label.sum())==cfg['pos'] and d.account_id.is_unique and d.fold.nunique()==cfg['folds'];assert (d.groupby('group_id').fold.nunique()<=1).all()
 ids=d.account_id.to_numpy(str);y=d.label.to_numpy(int)
 for name,(sc,rk) in cols.items():
  vals=d[sc].to_numpy();rank=np.empty(len(d),np.int64);rank[np.lexsort((ids,-vals))]=np.arange(1,len(d)+1);assert np.array_equal(rank,d[rk].to_numpy()),(task,name,'rank mismatch');assert np.isfinite(vals).all()
 return d,cols
def bootstrap(task):
 contract=json.loads((O/'CONTRACT.json').read_text());assert sha(Path(__file__))==contract['runner_sha256']
 for p,h in contract['input_sha256'].items():assert sha(R/p)==h,p
 d,cols=load(task);g,uni=pd.factorize(d.group_id,sort=True);ng=len(uni);y=d.label.to_numpy(np.int8);ids=d.account_id.to_numpy(str);k=EXPECTED[task]['k'];arrays={};names=['G','G_A','G_A_P']
 for name in names:
  z=d[cols[name][0]].to_numpy();o=np.lexsort((ids,-z));zs=z[o];ends=np.r_[np.flatnonzero(zs[:-1]!=zs[1:]),len(y)-1];arrays[name]=(g[o],y[o],ends);assert np.isfinite(average_precision_score(y,z))
 def stats(a,weights):
  gg,yy,e=a;w=weights[gg];cw=np.cumsum(w,dtype=np.int64);cp=np.cumsum(w*yy,dtype=np.int64)
  if cp[-1]==0 or cw[-1]<k:return np.array([np.nan,np.nan])
  we=cw[e];pe=cp[e];ok=we>0;ap=np.sum((pe[ok]/we[ok])*np.diff(np.r_[0,pe])[ok])/cp[-1];j=np.searchsorted(cw,k,side='left');before=cw[j-1] if j else 0;hit=(cp[j-1] if j else 0)+(k-before)*yy[j];return np.array([ap,hit],float)
 rng=np.random.default_rng(20261205);pairs=[('G_A_P','G_A'),('G_A_P','G'),('G_A','G')];draw={a+'-'+b:[] for a,b in pairs};start=time.monotonic()
 for it in range(2000):
  weights=np.bincount(rng.integers(0,ng,size=ng),minlength=ng);v={m:stats(arrays[m],weights) for m in names}
  for a,b in pairs:draw[a+'-'+b].append(v[a]-v[b])
  if (it+1)%250==0:print(task,'BOOTSTRAP',it+1,'seconds',round(time.monotonic()-start,1),flush=True)
 points={m:stats(arrays[m],np.ones(ng,np.int8)) for m in names};rows=[]
 for a,b in pairs:
  arr=np.asarray(draw[a+'-'+b]);pt=points[a]-points[b]
  for j,metric in enumerate(['AP_difference','positives_at_K_difference']):
   x=arr[:,j];x=x[np.isfinite(x)];lo,hi=np.quantile(x,[.025,.975]);rows.append({'task':task,'comparison':a+'-'+b,'metric':metric,'point':pt[j],'ci_low':lo,'ci_high':hi,'valid':len(x),'requested':2000,'K':k,'n':len(d),'positives':int(y.sum()),'groups':ng})
 pd.DataFrame(rows).to_csv(O/f'BOOTSTRAP_{task.upper()}.csv',index=False);print(pd.DataFrame(rows).to_string(index=False),flush=True)
def checks():
 d,cols=load('overall');ids=d.account_id.to_numpy(str);y=d.label.to_numpy(int);rows=[];lists=[]
 for m in ['G','G_A','G_A_P']:
  s=d[cols[m][0]].to_numpy();r=d[cols[m][1]].to_numpy();one={'model':m,'n':len(d),'positives':int(y.sum()),'AP':float(average_precision_score(y,s))}
  for k in [3033,83563]:
   t=r<=k;assert t.sum()==k;one[f'positive_at_{k}']=int(y[t].sum());one[f'precision_at_{k}']=float(y[t].mean())
  rows.append(one);z=d.loc[r<=3033,['account_id','label','fold']].copy();z['model']=m;z['score']=s[r<=3033];z['rank']=r[r<=3033];lists.append(z)
 pd.concat(lists).to_parquet(O/'ORIGINAL_TOP3033.parquet',index=False);save(O/'ORIGINAL_RANK_AND_LABEL_CHECK.json',{'rank_recomputed_and_exact_all_accounts':True,'rank_rule':'score descending, account ID ascending','models':rows,'raw_full_row_verification':str((R/'outputs/amlworld_hi_medium_top3033_leakage_audit_v1/RAW_FULL_ROW_IDENTITY.json').relative_to(R)),'account_label_recomputation':str((R/'outputs/amlworld_hi_medium_top3033_leakage_audit_v1/ACCOUNT_AND_FOLD_AUDIT_V2.json').relative_to(R))})
 o,cc=load('cycle');s=pd.read_parquet(SEARCH);assert len(s)==7736 and s.account_id.is_unique;j=o.merge(s,on='account_id',validate='one_to_one');assert len(j)==7728 and j.original_search_complete.notna().all();group=j.groupby('original_search_complete').agg(accounts=('label','size'),positives=('label','sum')).reset_index();features=json.loads((B/'18_typology_models/cycle/FEATURE_SETS.json').read_text())['cycle']['G_A_P'];assert features[871]=='cyx_search_complete';uses=[]
 for f in range(1,5):
  model=xgb.Booster();model.load_model(B/f'18_typology_models/cycle/CYCLE_PATTERN/G_A_P_fold{f}.json');w=model.get_score(importance_type='weight');gain=model.get_score(importance_type='total_gain');uses.append({'fold':f,'feature':'cyx_search_complete','number_of_splits':int(w.get('cyx_search_complete',0)),'gain_fraction':float(gain.get('cyx_search_complete',0)/sum(gain.values()))})
 result={'all_search_accounts':7736,'all_search_incomplete':int((~s.original_search_complete).sum()),'evaluation_accounts':len(j),'evaluation_not_included':7736-len(j),'evaluation_status':group.to_dict('records'),'enum_complete_does_not_change_original_search_incompleteness':True,'search_complete_feature_in_M3_only':True,'search_feature_usage':uses,'interpretation':'post-hoc outcome association does not establish causality or label leakage; search-incomplete does not mean no paths; process status and lower bounds require cautious interpretation'};save(O/'CYCLE_SEARCH_CHECK.json',result);print(json.dumps({'overall':rows,'cycle_search':result},ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 elif sys.argv[1]=='check':checks()
 elif sys.argv[1]=='bootstrap':bootstrap(sys.argv[2])
