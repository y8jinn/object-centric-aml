#!/usr/bin/env python3
"""Prove and test an exact group-level replacement for repeated pair scans."""
from pathlib import Path
import hashlib,json,runpy,sys
import pyarrow.parquet as pq
O=Path(__file__).resolve().parent;R=O.parents[1];OLD=R/'src/ocpm_boundary_feasibility.py';FAST=R/'src/hi_medium_exact_recurrence_recovery.py';scratch=O/'fast_recurrence_smoke';smoke=O/'FAST_RECURRENCE_SMOKE.json'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def prepare():
 assert not FAST.exists();s=OLD.read_text();a=s.index('  groups=[find(i) for i in range(n)];group_count=');b=s.index('  for i,(aid,t,events,roles,txprior,txout) in enumerate(execdata):',a)
 new='''  groups=[find(i) for i in range(n)];group_count=len(set(groups));repeat_pairs=set();eligible_pairs=set()
  # Different union-find groups have disjoint eventsets by construction.
  # A valid cross-group pair exists exactly when their extrema are >2880 apart.
  bounds={};byvariant=defaultdict(list)
  for i,g in enumerate(groups):
   t=int(ats[i]);lo,hi=bounds.get(g,(t,t));bounds[g]=(min(lo,t),max(hi,t))
   if variant_names[i] is not None:byvariant[variant_names[i]].append(i)
  gs=sorted(bounds)
  for gi,g in enumerate(gs):
   for h in gs[gi+1:]:
    if max(bounds[g][1]-bounds[h][0],bounds[h][1]-bounds[g][0])>2880:eligible_pairs.add((g,h))
  matches=[]
  for variant,ix in byvariant.items():
   for pos,i in enumerate(ix):
    for j in ix[pos+1:]:
     if groups[i]==groups[j] or abs(int(ats[i])-int(ats[j]))<=2880:continue
     pair=tuple(sorted((groups[i],groups[j])));repeat_pairs.add(pair);matches.append((i,j,pair))
  for i,j,pair in sorted(matches):recurrence.append({'account_id':row.account_id,'anchor_a':int(atx[i]),'anchor_b':int(atx[j]),'group_a':int(groups[i]),'group_b':int(groups[j]),'variant_class':variant_names[i]})
'''
 FAST.write_text(s[:a]+new+s[b:]);print('GENERATED',FAST,sha(FAST),flush=True)
def worker(work):
 d=runpy.run_path(str(O/'compact_execution_recovery.py'));m,_=d['module'](work);m.SRC=FAST;return m
def run_smoke():
 assert FAST.exists() and not scratch.exists() and not smoke.exists();scratch.mkdir()
 for n in ('04_fanin_candidates','02_ocel_graph'):(scratch/n).symlink_to((O/n).resolve())
 m=worker(scratch);m.init();m.batch(1,100);old=O/'15_fanin_executions/batches/00001_00100';new=scratch/'15_fanin_executions/batches/00001_00100';checks={}
 for name in ['FEATURES.parquet','ANCHOR_EXECUTION_WITNESSES.parquet','ANCHOR_STATUS.parquet','ROLE_TRANSITION_WITNESSES.parquet','RECURRENCE_WITNESSES.parquet']:
  a=pq.read_table(old/name);b=pq.read_table(new/name)
  if name=='FEATURES.parquet':a=a.drop(['seconds','rss_mb']);b=b.drop(['seconds','rss_mb'])
  assert a.equals(b,check_metadata=False),name;checks[name]={'rows':a.num_rows,'equal':True,'original_sha256':sha(old/name),'fast_sha256':sha(new/name)}
 assert json.loads((old/'RESOURCE_LIMITS.json').read_text())==json.loads((new/'RESOURCE_LIMITS.json').read_text())
 result={'status':'PASS','accounts':100,'source_484_sha256':sha(OLD),'fast_source_sha256':sha(FAST),'compact_worker_sha256':sha(O/'compact_execution_recovery.py'),'script_sha256':sha(Path(__file__)),'equivalence':'different overlap groups cannot share a TX; existence of times >2880 apart is decided exactly by group extrema; matching anchor pairs retain original order','checks':checks,'resource_limits_equal':True}
 smoke.write_text(json.dumps(result,indent=2)+'\n');print('FAST_SMOKE_PASS',flush=True)
if __name__=='__main__':
 if sys.argv[1:]==['prepare']:prepare()
 elif sys.argv[1:]==['smoke']:run_smoke()
 else:raise SystemExit('prepare | smoke')
