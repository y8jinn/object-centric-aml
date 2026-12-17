"""Resample paired study outcomes using the frozen sensitivity design."""
from pathlib import Path
import json,time
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score
p=Path(__file__).resolve().parent;d=pd.read_parquet(p/'OOF_SCORES.parquet');c=json.loads((p/'CONTRACT.json').read_text());y=d.label.to_numpy(np.int8);ids=d.account_id.to_numpy(str);g,_=pd.factorize(d.overall_group,sort=True);ng=int(g.max()+1);modes=['ACTUAL_PURGE']+[f'RANDOM_MATCHED_{x}' for x in c['repeats']];arrays={}
for mode in modes:
 for arm in ['M2','M3']:
  z=d[f'{mode}_score_{arm}'].to_numpy();order=np.lexsort((ids,-z));s=z[order];ends=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1];arrays[(mode,arm)]=(g[order],y[order],ends);assert np.isfinite(average_precision_score(y,z))
def stats(t,w0):
 groups,yy,ends=t;w=w0[groups];cw=np.cumsum(w,dtype=np.int64);cp=np.cumsum(w*yy,dtype=np.int64);we=cw[ends];pe=cp[ends];ok=we>0;ap=np.sum(pe[ok]/we[ok]*np.diff(np.r_[0,pe])[ok])/cp[-1];out=[ap]
 for k in [3033,19810]:
  j=np.searchsorted(cw,k);prev=cw[j-1] if j else 0;out.append((cp[j-1] if j else 0)+(k-prev)*yy[j])
 return np.array(out,dtype=float)
def differences(w):
 v={(m,a):stats(t,w) for (m,a),t in arrays.items()};deltas={m:v[(m,'M3')]-v[(m,'M2')] for m in modes};return {**{m:deltas[m] for m in modes},**{m+'_MINUS_PURGE':deltas[m]-deltas['ACTUAL_PURGE'] for m in modes[1:]}}
rng=np.random.default_rng(20261215);B=1000;one=np.ones(ng,np.int8);point=differences(one);draws={k:[] for k in point};start=time.monotonic()
for i in range(B):
 weights=np.bincount(rng.integers(0,ng,size=ng),minlength=ng);v=differences(weights)
 for k in draws:draws[k].append(v[k])
 if (i+1)%200==0:print('BOOTSTRAP',i+1,'seconds',round(time.monotonic()-start,1),flush=True)
rows=[]
for name,v in draws.items():
 a=np.asarray(v)
 for j,m in enumerate(['AP_delta_M3_M2','top3033_delta_M3_M2','top19810_delta_M3_M2']):
  lo,hi=np.quantile(a[:,j],[.025,.975]);rows.append({'contrast':name,'metric':m,'point':point[name][j],'ci_low':lo,'ci_high':hi,'reps':B,'seed':20261215,'groups':ng})
pd.DataFrame(rows).to_csv(p/'GROUP_BOOTSTRAP.csv',index=False);print(pd.DataFrame(rows).to_string(index=False),flush=True)
