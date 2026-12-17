#!/usr/bin/env python3
"""Construct strong groups and check structural dependencies."""
import hashlib,json
from pathlib import Path
import duckdb,numpy as np,pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

R=Path(__file__).resolve().parents[1]
V=R/'outputs/amlworld_cycle_pattern_truth_audit_v2'
O=R/'outputs/amlworld_cycle_pattern_evaluation_report_v1'
GRAPH=R/'outputs/amlworld_account_event_ocel_v1/full/transaction_edges.parquet'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
class DSU:
 def __init__(self,x):self.p={a:a for a in x}
 def find(self,x):
  while x!=self.p[x]:self.p[x]=self.p[self.p[x]];x=self.p[x]
  return x
 def union(self,a,b):
  a,b=self.find(a),self.find(b)
  if a!=b:self.p[max(a,b)]=min(a,b)
def main():
 assert not O.exists()
 for n,h in json.loads((V/'SHA256.json').read_text()).items():assert sha(V/n)==h,n
 s=json.loads((V/'SUMMARY.json').read_text());a=pd.read_parquet(V/'CANDIDATE_PATTERN_TRUTH.parquet');out=[];maps=[]
 db=duckdb.connect();db.execute('SET threads=2')
 for hop in (5,3,2):
  z=a[a.hop==hop].copy();d=DSU(z.account_id)
  for _,g in z.groupby('group_id'):
   xs=g.account_id.tolist()
   for x in xs[1:]:d.union(xs[0],x)
  db.register('candidate_current',z[['account_id']]);edges=db.execute("""SELECT DISTINCT t.source,t.target FROM read_parquet(?) t JOIN candidate_current a ON t.source=a.account_id JOIN candidate_current b ON t.target=b.account_id WHERE t.minute>=TIMESTAMP '2022-09-02' AND t.minute<TIMESTAMP '2022-09-18 16:19'""",[str(GRAPH)]).fetchall()
  for x,y in edges:d.union(x,y)
  z['strong_group']=z.account_id.map(d.find);group=z.groupby('strong_group').agg(n=('account_id','size'),p=('listed_complete_cycle_positive','sum'));group['u']=group.n-group.p
  yy=z.listed_complete_cycle_positive.astype(int).to_numpy();gg=z.strong_group.to_numpy();folds=[]
  if len(group)>=5 and group.p.gt(0).sum()>=5 and group.u.gt(0).sum()>=5:
   for i,(tr,va) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=20260807).split(np.zeros(len(z)),yy,gg),1):
    assert not set(gg[tr])&set(gg[va]); folds.append({'fold':i,'train_positive':int(yy[tr].sum()),'train_unlisted':int(len(tr)-yy[tr].sum()),'valid_positive':int(yy[va].sum()),'valid_unlisted':int(len(va)-yy[va].sum())})
  out.append({'hop':hop,'groups':len(group),'positive_bearing_groups':int(group.p.gt(0).sum()),'unlisted_bearing_groups':int(group.u.gt(0).sum()),'largest_group':int(group.n.max()),'direct_cross_group_edges_after_union':sum(d.find(x)!=d.find(y) for x,y in edges),'conditional_folds':folds,'all_folds_have_both_proxy_classes':bool(folds and all(min(x['train_positive'],x['train_unlisted'],x['valid_positive'],x['valid_unlisted'])>0 for x in folds)),'certified_negative_folds_feasible':False})
  maps.append(z[['account_id','hop','strong_group']])
 assert s['pattern_match_status']=={'EXACT_UNIQUE':3209} and s['cycle_match_status']=={'EXACT_UNIQUE':287}
 O.mkdir(mode=0o700);pd.concat(maps).to_parquet(O/'STRONG_GROUPS.parquet',index=False)
 (O/'STRONG_SPLIT_DIAGNOSTIC.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
 r={x['hop']:x for x in s['hop_results']};q={x['hop']:x for x in out}
 (O/'INPUT_SHA256.json').write_text(json.dumps({'prior_audit_manifest':sha(V/'SHA256.json'),'runner':sha(Path(__file__))},indent=2)+'\n')
 (O/'SHA256.json').write_text(json.dumps({p.name:sha(p) for p in sorted(O.iterdir()) if p.is_file()},indent=2)+'\n')
 print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
