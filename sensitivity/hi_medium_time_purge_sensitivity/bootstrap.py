"""Resample paired study outcomes using the frozen sensitivity design."""
from pathlib import Path
import sys,time
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score
p=Path(__file__).resolve().parent;mode=sys.argv[1];assert (p/f'COMPLETE_{mode}.json').exists();d=pd.read_parquet(p/'COHORT_AND_PURGE.parquet');d=d if mode=='DIRECT_WITNESS_PURGE' else d[d.eligible];d=d.reset_index(drop=True);g,_=pd.factorize(d.group_id,sort=True);ng=int(g.max()+1);y=d.label.to_numpy(np.int8);fold=d.fold.to_numpy();ids=d.account_id.to_numpy(str);a={}
for m in ['M0','M2','M3']:
 s=np.full(len(d),np.nan)
 for k in range(1,6):s[fold==k]=np.load(p/f'PRED_{mode}_{m}_F{k}.npy')
 assert np.isfinite(s).all();o=np.lexsort((ids,-s));ss=s[o];a[m]=(g[o],y[o],np.r_[np.flatnonzero(ss[:-1]!=ss[1:]),len(y)-1]);assert np.isfinite(average_precision_score(y,s))
def stat(t,gw):
 g,yy,e=t;w=gw[g];cw=np.cumsum(w,dtype=np.int64);cp=np.cumsum(w*yy,dtype=np.int64);ce=cw[e];pe=cp[e];ok=ce>0;ap=np.sum(pe[ok]/ce[ok]*np.diff(np.r_[0,pe])[ok])/cp[-1];hits=[]
 for k in [3033,83563]:
  j=np.searchsorted(cw,k,side='left');before=cw[j-1] if j else 0;hits.append(int((cp[j-1] if j else 0)+(k-before)*yy[j]))
 return np.array([ap,*hits])
rng=np.random.default_rng(20261205);B=1000;results={k:[] for k in ['M0','M2']};one=np.ones(ng,np.int8);t=time.monotonic()
for i in range(B):
 w=np.bincount(rng.integers(0,ng,size=ng),minlength=ng);v={m:stat(a[m],w) for m in a}
 for base in results:results[base].append(v['M3']-v[base])
 if (i+1)%100==0:print(mode,'BOOTSTRAP',i+1,'seconds',round(time.monotonic()-t,1),flush=True)
rows=[]
for base,r in results.items():
 vals=np.asarray(r);point=stat(a['M3'],one)-stat(a[base],one)
 for j,metric in enumerate(['AP','positives@3033','positives@83563']):
  lo,hi=np.quantile(vals[:,j],[.025,.975]);rows.append({'condition':mode,'comparison':f'M3-{base}','metric':metric,'point':point[j],'ci_low':lo,'ci_high':hi,'replicates':B,'seed':20261205,'groups':ng})
pd.DataFrame(rows).to_csv(p/f'GROUP_BOOTSTRAP_{mode}.csv',index=False);print(pd.DataFrame(rows).to_string(index=False),flush=True)
