#!/usr/bin/env python3
"""Resume immutable LI execution batches, stopping on any error or hash mismatch."""
import hashlib,json,subprocess,sys,time
from pathlib import Path
import psutil
R=Path(__file__).resolve().parents[1]
O=R/'outputs/amlworld_li_small_validation_v1/15_fanin_executions'
P=R/'src/li_fanin_execution_batch.py'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
def validate(a,b):
 d=O/'batches'/f'{a:05d}_{b:05d}';m=json.loads((d/'LI_BATCH_DONE.json').read_text())
 assert (m['start'],m['end'],m['accounts'])==(a,b,b-a+1)
 for name,digest in m['hashes'].items():assert sha(d/name)==digest,(d,name)
 return m
def main():
 plan=json.loads((O/'PLAN.json').read_text());assert sha(P)==plan['adapter_sha256'];validate(1,100)
 for a in range(101,plan['count']+1,1000):
  b=min(a+999,plan['count']);d=O/'batches'/f'{a:05d}_{b:05d}'
  if d.exists():
   validate(a,b);print('REUSED',a,b,flush=True);continue
  if psutil.disk_usage(O).free<2*1024**3:raise RuntimeError('Less than 2 GiB free: stop')
  log=O/f'batch_{a:05d}_{b:05d}.log';assert not log.exists();t=time.monotonic()
  with log.open('x') as f:r=subprocess.run([sys.executable,'-B',str(P),'batch','--start',str(a),'--end',str(b)],stdout=f,stderr=subprocess.STDOUT,timeout=1800)
  if r.returncode:raise RuntimeError(f'Batch {a}..{b} failed: inspect {log}; no automatic retry')
  m=validate(a,b);print('DONE',a,b,'secs',round(time.monotonic()-t,1),'unresolved',m['unresolved_anchors'],flush=True)
 print('ALL_BATCHES_VALIDATED',flush=True)
if __name__=='__main__':main()
