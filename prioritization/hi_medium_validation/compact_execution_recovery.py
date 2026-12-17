#!/usr/bin/env python3
"""Versioned exact-equivalent worker: do not retain event dictionaries after use."""
from pathlib import Path
import hashlib,json,sys,types
import pyarrow.parquet as pq
O=Path(__file__).resolve().parent;R=O.parents[1];SRC=R/'src/li_fanin_execution_batch.py';OLD=R/'src/ocpm_boundary_feasibility.py';scratch=O/'compact_recovery_smoke';smoke=O/'COMPACT_RECOVERY_SMOKE.json'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def module(work):
 text=SRC.read_text()
 for a,b in [('amlworld_li_small_validation_v1','amlworld_hi_medium_validation_v1'),('LI-Small','HI-Medium'),('2022-09-17 15:29:00','2022-09-28 15:59:00'),('datetime(2022,9,17,15,29)','datetime(2022,9,28,15,59)'),('712688','2087786'),('LI_BATCH_DONE','HI_MEDIUM_BATCH_DONE'),('82865','330668')]:text=text.replace(a,b)
 marker='text=SRC.read_text();text=rep(text,'
 injection="text=SRC.read_text();old='execdata.append((aid,t,events,roles,txprior,txout))';new='execdata.append((aid,t,members,None,txprior,txout))';assert text.count(old)==2;text=text.replace(old,new);text=rep(text,"
 assert text.count(marker)==1 and OLD.read_text().count('execdata.append((aid,t,events,roles,txprior,txout))')==2
 text=text.replace(marker,injection)
 m=types.ModuleType('compact_worker');m.__file__=str(SRC);m.__name__='compact_worker';exec(compile(text,str(SRC),'exec'),m.__dict__);m.O=work;m.ROOT=work/'15_fanin_executions'
 return m,hashlib.sha256(text.encode()).hexdigest()
def run_smoke():
 assert not scratch.exists() and not smoke.exists();scratch.mkdir()
 for name in ('04_fanin_candidates','02_ocel_graph'):(scratch/name).symlink_to((O/name).resolve())
 m,generated=module(scratch);m.init();m.batch(1,100)
 old=O/'15_fanin_executions/batches/00001_00100';new=scratch/'15_fanin_executions/batches/00001_00100';files=['FEATURES.parquet','ANCHOR_EXECUTION_WITNESSES.parquet','ANCHOR_STATUS.parquet','ROLE_TRANSITION_WITNESSES.parquet','RECURRENCE_WITNESSES.parquet'];checks={}
 for name in files:
  a=pq.read_table(old/name);b=pq.read_table(new/name)
  if name=='FEATURES.parquet':a=a.drop(['seconds','rss_mb']);b=b.drop(['seconds','rss_mb'])
  assert a.equals(b,check_metadata=False),name
  checks[name]={'rows':a.num_rows,'equal':True,'original_sha256':sha(old/name),'compact_sha256':sha(new/name)}
 a=json.loads((old/'RESOURCE_LIMITS.json').read_text());b=json.loads((new/'RESOURCE_LIMITS.json').read_text());assert a==b
 d={'status':'PASS','accounts':100,'scope':'all feature values excluding runtime and RSS, every anchor, TX witness, role transition, recurrence and resource limit entry','only_change':'store sorted TX IDs rather than retaining event dictionaries and unused roles after each anchor; later sorted(events) output identical','source_484_sha256':sha(OLD),'source_821_sha256':sha(SRC),'recovery_script_sha256':sha(Path(__file__)),'generated_adapter_sha256':generated,'checks':checks,'resource_limits_equal':True}
 smoke.write_text(json.dumps(d,indent=2)+'\n');print(json.dumps(d),flush=True)
def run_batch(first,last):
 d=json.loads(smoke.read_text());assert d['status']=='PASS' and d['source_484_sha256']==sha(OLD) and d['source_821_sha256']==sha(SRC) and d['recovery_script_sha256']==sha(Path(__file__))
 m,generated=module(O);assert generated==d['generated_adapter_sha256'];m.batch(first,last)
if __name__=='__main__':
 if sys.argv[1:]==['smoke']:run_smoke()
 elif len(sys.argv)==4 and sys.argv[1]=='batch':run_batch(int(sys.argv[2]),int(sys.argv[3]))
 else:raise SystemExit('smoke | batch FIRST LAST')
