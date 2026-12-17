"""Resample paired study outcomes using the frozen sensitivity design."""
from pathlib import Path
import json,time
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
p=Path(__file__).resolve().parent;c=json.loads((p/'CONTRACT.json').read_text());d=pd.read_parquet(p/'OOF_SCORES.parquet');y=d.label.to_numpy(np.int8);ids=d.account_id.to_numpy(str);groups,_=pd.factorize(d.group_id,sort=True);ng=int(groups.max()+1);k=386;names=list(c['feature_sets']);arrays={}
for n in names:
 s=d['score_'+n].to_numpy();o=np.lexsort((ids,-s));ss=s[o];arrays[n]=(groups[o],y[o],np.r_[np.flatnonzero(ss[:-1]!=ss[1:]),len(y)-1]);assert np.isfinite(s).all()
def stat(a,wt):
 g,yy,end=a;w=wt[g];cw=np.cumsum(w,dtype=np.int64);cp=np.cumsum(w*yy,dtype=np.int64)
 if cp[-1]==0 or cw[-1]<k:return np.array([np.nan,np.nan])
 w2=cw[end];p2=cp[end];ok=w2>0;ap=np.sum(p2[ok]/w2[ok]*np.diff(np.r_[0,p2])[ok])/cp[-1];j=np.searchsorted(cw,k);before=cw[j-1] if j else 0;hits=(cp[j-1] if j else 0)+(k-before)*yy[j];return np.array([ap,hits])
pairs=[('G_C_STATUS','G_C'),('G_C_P_NO_STATUS','G_C'),('G_C_P','G_C_P_NO_STATUS'),('G_C_P','G_C')];one=np.ones(ng,np.int8);points={n:stat(a,one) for n,a in arrays.items()};vals={a+' - '+b:[] for a,b in pairs};rng=np.random.default_rng(20261205);begin=time.monotonic()
for i in range(2000):
 weights=np.bincount(rng.integers(0,ng,size=ng),minlength=ng);v={n:stat(a,weights) for n,a in arrays.items()}
 for a,b in pairs:vals[a+' - '+b].append(v[a]-v[b])
rows=[]
for a,b in pairs:
 z=np.asarray(vals[a+' - '+b]);pt=points[a]-points[b]
 for j,metric in enumerate(['AP','positive_at_386']):
  x=z[:,j];x=x[np.isfinite(x)];lo,hi=np.quantile(x,[.025,.975]);rows.append({'comparison':a+' - '+b,'metric':metric,'point':pt[j],'ci_low':lo,'ci_high':hi,'repetitions':len(x),'seed':20261205,'groups':ng})
pd.DataFrame(rows).to_csv(p/'GROUP_BOOTSTRAP.csv',index=False)
sub=[]
for status,q in d.groupby('original_search_complete'):
 yy=q.label.to_numpy(int)
 for n in names:
  sc=q['score_'+n].to_numpy();hit=q[q['rank_'+n]<=k];sub.append({'original_search_complete':bool(status),'model':n,'accounts':len(q),'positive':int(yy.sum()),'prevalence':float(yy.mean()),'within_subgroup_AP':float(average_precision_score(yy,sc)),'within_subgroup_AUROC':float(roc_auc_score(yy,sc)),'global_top386_accounts':len(hit),'global_top386_positives':int(hit.label.sum())})
pd.DataFrame(sub).to_csv(p/'SEARCH_STATUS_SUBGROUPS.csv',index=False);print('BOOTSTRAP\n'+pd.DataFrame(rows).to_string(index=False)+'\nSUBGROUPS\n'+pd.DataFrame(sub).to_string(index=False),flush=True)
