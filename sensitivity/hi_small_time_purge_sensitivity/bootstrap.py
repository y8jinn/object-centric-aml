"""Resample paired study outcomes using the frozen sensitivity design."""
from pathlib import Path
import numpy as np,pandas as pd
p=Path(__file__).resolve().parent;d=pd.read_parquet(p/'OOF_SCORES.parquet');g,_=pd.factorize(d.overall_group,sort=True);ng=int(g.max()+1);y=d.label.to_numpy(np.int8);ids=d.account_id.to_numpy(str);a={}
for mode in ['TIME_REDUCED','TIME_REDUCED_PLUS_DIRECT_PURGE']:
 for m in ['M0','M2','M3']:
  s=d[f'{mode}_score_{m}'].to_numpy();o=np.lexsort((ids,-s));ss=s[o];a[(mode,m)]=(g[o],y[o],np.r_[np.flatnonzero(ss[:-1]!=ss[1:]),len(y)-1])
def stat(t,gw):
 g,yy,e=t;w=gw[g];cw=np.cumsum(w,dtype=np.int64);cp=np.cumsum(w*yy,dtype=np.int64);ce=cw[e];pe=cp[e];ok=ce>0;ap=np.sum(pe[ok]/ce[ok]*np.diff(np.r_[0,pe])[ok])/cp[-1];hits=[]
 for k in [3033,19810]:
  j=np.searchsorted(cw,k,side='left');before=cw[j-1] if j else 0;hits.append(int((cp[j-1] if j else 0)+(k-before)*yy[j]))
 return np.array([ap,*hits])
rng=np.random.default_rng(20261205);B=1000;results={key:[] for key in [(mo,base) for mo in ['TIME_REDUCED','TIME_REDUCED_PLUS_DIRECT_PURGE'] for base in ['M0','M2']]};one=np.ones(ng,np.int8)
for i in range(B):
 weights=np.bincount(rng.integers(0,ng,size=ng),minlength=ng)
 for mode in ['TIME_REDUCED','TIME_REDUCED_PLUS_DIRECT_PURGE']:
  v={m:stat(a[(mode,m)],weights) for m in ['M0','M2','M3']}
  for base in ['M0','M2']:results[(mode,base)].append(v['M3']-v[base])
 if (i+1)%200==0:print('BOOTSTRAP',i+1,flush=True)
rows=[]
for (mode,base),r in results.items():
 vals=np.asarray(r);point=stat(a[(mode,'M3')],one)-stat(a[(mode,base)],one)
 for j,metric in enumerate(['AP','positives@3033','positives@19810']):
  lo,hi=np.quantile(vals[:,j],[.025,.975]);rows.append({'mode':mode,'comparison':f'M3-{base}','metric':metric,'point':point[j],'ci_low':lo,'ci_high':hi,'replicates':B,'seed':20261205})
pd.DataFrame(rows).to_csv(p/'GROUP_BOOTSTRAP.csv',index=False);print(pd.DataFrame(rows).to_string(index=False),flush=True)
