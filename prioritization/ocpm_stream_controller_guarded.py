"""Checkpointed batch controller; no labels, training, or API. Global run requires explicit flag."""
import argparse,json,os,sys,time,hashlib,subprocess,fcntl,signal,ctypes,resource
from pathlib import Path
import psutil,pandas as pd
R=Path(__file__).resolve().parents[1];W=R/'src/ocpm_stream_batch_worker.py';ROOT=R/'outputs/amlworld_ocpm_streaming_preflight_v1'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def atomic(p,x):
 tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n');os.replace(tmp,p)
def check_batch(path,start,end,contract):
 m=json.loads((path/'BATCH_MANIFEST.json').read_text());assert (m['start'],m['end'])==(start,end) and m['contract']==contract
 actual={str(p.relative_to(path)) for p in path.rglob('*') if p.is_file() and p.name!='BATCH_MANIFEST.json'};assert actual==set(m['files'])
 assert all(sha(path/k)==v for k,v in m['files'].items())
 f=pd.read_parquet(path/'FEATURES.parquet',columns=['account_id','candidate_id','phase3_rank']);assert len(f)==end-start+1 and f.account_id.is_unique and set(f.phase3_rank)==set(range(start,end+1));return set(f.account_id)
def main():
 q=argparse.ArgumentParser();q.add_argument('--output',type=Path,default=ROOT);q.add_argument('--start',type=int,default=2034);q.add_argument('--end',type=int,default=4033);q.add_argument('--batch-size',type=int,default=100);q.add_argument('--max-new-batches',type=int,default=9999);q.add_argument('--rss-limit-mib',type=int,default=2048);q.add_argument('--authorize-global-generation',action='store_true');q.add_argument('--sample-preflight',action='store_true');q.add_argument('--address-space-limit-mib',type=int,default=4096);a=q.parse_args()
 assert 1<=a.start<=a.end<=60663 and 1<=a.batch_size<=500 and 1200<=a.rss_limit_mib<=8192 and 3072<=a.address_space_limit_mib<=16384
 if not (2034<=a.start<=a.end<=4033):
  if a.sample_preflight:assert a.end-a.start+1<=100,'preflight restricted to 100 accounts'
  else:assert a.authorize_global_generation,'global generation requires explicit separate authorization'
 a.output.mkdir(parents=True,exist_ok=True);(a.output/'batches').mkdir(exist_ok=True);(a.output/'staging').mkdir(exist_ok=True)
 with (a.output/'LOCK').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  guard=R/'outputs/amlworld_ocpm_global_source_guard_v1/SOURCE_SHA256.json'
  assert sha(guard)=='6a1050999d1b5392593515ffc00a4447d3400b740cc9571afa20da68fe8bf97d','source guard hash changed'
  sources=json.loads(guard.read_text());assert all(sha(R/k)==v for k,v in sources.items()),'frozen source SHA mismatch'
  def stamp(p):
   z=p.stat();return (z.st_dev,z.st_ino,z.st_size,z.st_mtime_ns,z.st_ctime_ns)
  stamps={k:stamp(R/k) for k in sources};guard_stamp=stamp(guard)
  def require_sources_unchanged():assert stamp(guard)==guard_stamp and all(stamp(R/k)==v for k,v in stamps.items()),'source changed while running'
  contract={'start':a.start,'end':a.end,'batch_size':a.batch_size,'rss_limit_mib':a.rss_limit_mib,'address_space_limit_mib':a.address_space_limit_mib,'blas_threads':1,'source_guard_sha256':sha(guard),'worker_sha256':sha(W),'legacy_definition_sha256':sha(R/'src/ocpm_boundary_feasibility.py'),'fi_control_sha256':sha(R/'src/ocpm_fi_matched_24h_controls.py'),'graph_sha256':json.loads((R/'outputs/amlworld_account_event_ocel_v1/full/manifest.json').read_text())['graph_sha256'],'definition':'legacy 9/2-9/18 24h; anchor diagnostics additive; 9/1 warm-up excluded; candidate labels never accessed','model_reference_variant_ids':False}
  cp=a.output/'CONTRACT.json'
  if cp.exists():assert json.loads(cp.read_text())==contract,'contract changed; start a new output version'
  else:atomic(cp,contract)
  ranges=[(i,min(i+a.batch_size-1,a.end)) for i in range(a.start,a.end+1,a.batch_size)];seen=set();done=0;new=0
  for st,en in ranges:
   require_sources_unchanged()
   target=a.output/'batches'/f'{st:05d}_{en:05d}'
   if target.exists():
    current=check_batch(target,st,en,contract);assert not seen.intersection(current),'duplicate account';seen.update(current);done+=1;continue
   if new>=a.max_new_batches:break
   stage=a.output/'staging'/f'{st:05d}_{en:05d}_{os.getpid()}_{time.time_ns()}';stage.mkdir();payload=stage/'payload';log=stage/'worker.log';env=os.environ.copy();env.pop('OPENAI_API_KEY',None);env.pop('OPENAI_PROJECT_ID',None);env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
   cmd=[sys.executable,'-B',str(W),'--start',str(st),'--end',str(en),'--output',str(payload)];t=time.monotonic();peak=0;stop=None
   parent_pid=os.getpid()
   def ensure_child_stops_with_parent():
    lim=a.address_space_limit_mib*1048576
    resource.setrlimit(resource.RLIMIT_AS,(lim,lim))
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(1,signal.SIGKILL,0,0,0)!=0:os._exit(120)
    if os.getppid()!=parent_pid:os._exit(121)
   with log.open('wb') as f:
    child=subprocess.Popen(cmd,cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT,preexec_fn=ensure_child_stops_with_parent);p=psutil.Process(child.pid)
    while child.poll() is None:
     try:
      rss=p.memory_info().rss+sum(x.memory_info().rss for x in p.children(recursive=True));peak=max(peak,rss)
      if rss>a.rss_limit_mib*1048576:stop='RSS_WATCHDOG_LIMIT';child.kill();break
     except (psutil.NoSuchProcess,psutil.AccessDenied):pass
     time.sleep(.10)
    rc=child.wait()
   if rc!=0 or stop:
    atomic(stage/'FAILURE.json',{'start':st,'end':en,'reason':stop or 'WORKER_FAILED','exit_code':rc,'peak_rss_mib':peak/1048576,'preserved':True});print('STOP',st,en,stop or 'WORKER_FAILED','log',str(log),flush=True);break
   require_sources_unchanged()
   check=json.loads((payload/'BATCH_CHECKS.json').read_text());assert check['accounts']==en-st+1 and not check['time_limit_occurred'],'nondeterministic account time bound reached'
   files={str(p.relative_to(payload)):sha(p) for p in sorted(payload.rglob('*')) if p.is_file()};atomic(payload/'BATCH_MANIFEST.json',{'start':st,'end':en,'contract':contract,'files':files,'peak_rss_mib':round(peak/1048576,2),'seconds':round(time.monotonic()-t,3)})
   # The directory rename is the commit point; staged/orphaned work is not an input on resume.
   os.replace(payload,target);current=check_batch(target,st,en,contract);assert not seen.intersection(current),'duplicate account';seen.update(current);done+=1;new+=1
   print('COMMIT',st,en,'accounts',len(current),'rss_mib',round(peak/1048576,1),'elapsed_s',round(time.monotonic()-t,2),flush=True)
  atomic(a.output/'CHECKPOINT.json',{'planned_accounts':a.end-a.start+1,'committed_batches':done,'committed_accounts':len(seen),'new_batches_this_run':new,'uncommitted':a.end-a.start+1-len(seen),'operational_selection_changed':False,'labels_read':False,'api_calls':0});print('CHECKPOINT',done,len(seen),'/',a.end-a.start+1,flush=True)
if __name__=='__main__':main()
