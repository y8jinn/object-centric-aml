"""Collect transaction witnesses for a subset of the sensitivity cohort."""
from pathlib import Path
import duckdb, json,time,hashlib,shutil
import pyarrow.parquet as pq
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent;B=R/'outputs/amlworld_hi_medium_validation_v1';S=B/'13_overall_models/OOF_AVAILABLE_ARMS.parquet';files=sorted((B/'15_fanin_executions/batches').glob('*/ANCHOR_EXECUTION_WITNESSES.parquet'));assert len(files)==336
D=O/'witness_partitions';D.mkdir(exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(8388608),b''):h.update(c)
 return h.hexdigest()
plan={'policy':'per-source batch DISTINCT (account,fold,txid); exact all physical_txids; no truncation; deterministic sorted list; duplicates across batches safe under subsequent bitwise union','files':len(files),'input_contract_sha256':sha(O/'CONTRACT.json'),'source_code_sha256':sha(Path(__file__)),'duckdb_limit':'24GB','reserve_free_disk_gib':15,'original_error':'one-shot global distinct exceeded 32GB memory limit; no original data changed'}
p=O/'WITNESS_BATCH_PLAN_V2.json'
if p.exists():assert json.loads(p.read_text())==plan
else:p.write_text(json.dumps(plan,indent=2)+'\n')
d=duckdb.connect();d.execute('SET threads=4');d.execute("SET memory_limit='24GB'");d.execute('SET preserve_insertion_order=false');d.execute(f"SET temp_directory='{O}/duckdb_tmp'");d.execute("SET max_temp_directory_size='80GB'");d.execute(f"CREATE TEMP TABLE s AS SELECT account_id,fold FROM read_parquet('{S}')")
t=time.monotonic();tot=0
for i,f in enumerate(files,1):
 dst=D/(f.parent.name+'.parquet');meta=D/(f.parent.name+'.json')
 if meta.exists():
  x=json.loads(meta.read_text());assert dst.exists() and sha(dst)==x['output_sha256'] and sha(f)==x['input_sha256'];tot+=x['rows'];continue
 if dst.exists():raise RuntimeError(f'incomplete batch checkpoint {dst}')
 if shutil.disk_usage(O).free<15*1024**3:raise RuntimeError('disk reserve < 15 GiB')
 t0=time.monotonic();d.execute("COPY (SELECT DISTINCT w.account_id,s.fold,UNNEST(w.physical_txids) txid FROM read_parquet(?) w JOIN s ON s.account_id=w.account_id) TO '"+str(dst).replace("'","''")+"' (FORMAT PARQUET,COMPRESSION ZSTD)",[str(f)])
 n=pq.read_metadata(dst).num_rows;tot+=n;meta.write_text(json.dumps({'input_sha256':sha(f),'output_sha256':sha(dst),'rows':n,'seconds':round(time.monotonic()-t0,2)})+'\n')
 if i%10==0 or i==1:print('BATCH',i,'/',len(files),'rows',tot,'seconds',round(time.monotonic()-t,1),flush=True)
print('WITNESS PARTITIONS COMPLETE',len(files),tot,round(time.monotonic()-t,1),flush=True)
