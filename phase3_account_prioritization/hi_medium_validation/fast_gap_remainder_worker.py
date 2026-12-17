#!/usr/bin/env python3
"""Compute each remaining gap segment in isolated fast-worker storage."""
from pathlib import Path
import hashlib,json,runpy,sys
O=Path(__file__).resolve().parent;R=O.parents[1];scratch=O/'fast_gap_remainder';B=O/'15_fanin_executions/batches'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
 return h.hexdigest()
assert json.loads((O/'FAST_HIGH_PROMOTION.json').read_text())['state']=='PASS';smoke=json.loads((O/'FAST_RECURRENCE_SMOKE.json').read_text());math=json.loads((O/'FAST_RECURRENCE_MATHEMATICAL_VALIDATION.json').read_text());assert smoke['status']==math['status']=='PASS' and smoke['fast_source_sha256']==sha(R/'src/hi_medium_exact_recurrence_recovery.py') and smoke['compact_worker_sha256']==sha(O/'compact_execution_recovery.py')
d=runpy.run_path(str(O/'fast_recurrence_recovery.py'))
if sys.argv[1:]==['init']:
 assert not scratch.exists();scratch.mkdir()
 for n in ('04_fanin_candidates','02_ocel_graph'):(scratch/n).symlink_to((O/n).resolve())
 m=d['worker'](scratch);m.init();print('INIT_PASS',flush=True)
elif len(sys.argv)==4 and sys.argv[1]=='batch':
 first,last=map(int,sys.argv[2:]);assert (first,last) in [(313534,313534),(313535,313535),(313536,314100)]
 dest=B/f'{first:05d}_{last:05d}';source=scratch/'15_fanin_executions/batches'/dest.name;assert not dest.exists() and not source.exists();m=d['worker'](scratch);m.batch(first,last)
 done=json.loads((source/'HI_MEDIUM_BATCH_DONE.json').read_text());assert (done['start'],done['end'],done['accounts'])==(first,last,last-first+1)
 for name,h in done['hashes'].items():assert sha(source/name)==h
 source.rename(dest);assert sha(dest/'HI_MEDIUM_BATCH_DONE.json')
 print('PROMOTED',first,last,flush=True)
else:raise SystemExit('init | batch FIRST LAST')
