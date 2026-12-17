#!/usr/bin/env python3
"""Paired cluster bootstrap of frozen overall OOF, no refitting."""
from pathlib import Path
import time
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score
R=Path(__file__).resolve().parents[2]; O=Path(__file__).resolve().parent
d=pd.read_parquet(R/'outputs/amlworld_overall_conditional_modules_v1/OOF_SCORES.parquet')
assert len(d)==396218 and d.account_id.is_unique and d.label.sum()==5943
groups,uni=pd.factorize(d.overall_group,sort=True); ng=len(uni)
y=d.label.to_numpy(np.int8); ids=d.account_id.to_numpy(str); k=19810
arrays={}
for model in ('M0','M2','M3'):
 s=d['score_'+model].to_numpy(); order=np.lexsort((ids,-s)); ss=s[order]
 ends=np.r_[np.flatnonzero(ss[:-1]!=ss[1:]),len(y)-1]
 arrays[model]=(groups[order],y[order],ends)
 assert np.isclose(average_precision_score(y,s), {'M0':.407315,'M2':.410894,'M3':.421791}[model],atol=1e-6)
def stats(a,weights):
 g,yy,ends=a; w=weights[g]; cum=np.cumsum(w,dtype=np.int64); pos=np.cumsum(w*yy,dtype=np.int64)
 denom=pos[-1]
 if denom==0:return (np.nan,np.nan)
 cp=pos[ends];cw=cum[ends]; nz=cw>0
 add=np.diff(np.r_[0,cp]); ap=np.sum((cp[nz]/cw[nz])*add[nz])/denom
 j=np.searchsorted(cum,k,side='left')
 if j>=len(cum):return ap,np.nan
 prev=cum[j-1] if j else 0; hit=(pos[j-1] if j else 0)+(k-prev)*yy[j]
 return float(ap),int(hit)
rng=np.random.default_rng(20261205); B=2000; out=[]; t=time.monotonic()
for b in range(B):
 weights=np.bincount(rng.integers(0,ng,size=ng),minlength=ng)
 v={m:stats(arrays[m],weights) for m in arrays}
 out.append({'replicate':b,**{f'{m}_AP':v[m][0] for m in v},**{f'{m}_top_positive':v[m][1] for m in v}})
 if (b+1)%200==0:print('BOOTSTRAP',b+1,'elapsed',round(time.monotonic()-t,1),flush=True)
res=pd.DataFrame(out); res.to_csv(O/'BOOTSTRAP_REPLICATES.csv.gz',index=False,compression='gzip')
summary=[]
for base in ('M0','M2'):
 for suffix in ('AP','top_positive'):
  diff=res['M3_'+suffix]-res[base+'_'+suffix]; valid=diff.dropna(); lo,hi=np.quantile(valid,[.025,.975]);
  w=np.ones(ng,dtype=np.int8); point=stats(arrays['M3'],w)[suffix=='top_positive']-stats(arrays[base],w)[suffix=='top_positive']
  summary.append({'comparison':f'M3−{base}','metric':suffix,'point':point,'ci_low':float(lo),'ci_high':float(hi),'valid_replicates':len(valid),'requested_replicates':B,'seed':20261205,'K':k})
pd.DataFrame(summary).to_csv(O/'BOOTSTRAP_SUMMARY.csv',index=False)
print(pd.DataFrame(summary).to_string(index=False),flush=True)
