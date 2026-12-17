#!/usr/bin/env python3
"""Provide typed zero-row views of zero-column witnesses without changing data."""
from pathlib import Path
import hashlib,json,os
import pyarrow as pa,pyarrow.parquet as pq
O=Path(__file__).resolve().parent;B=O/'15_fanin_executions/batches';OUT=O/'19_empty_witness_overlays'
names=['ANCHOR_EXECUTION_WITNESSES.parquet','ANCHOR_STATUS.parquet','ROLE_TRANSITION_WITNESSES.parquet','RECURRENCE_WITNESSES.parquet']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def prepare():
 assert not OUT.exists();parts=sorted([p for p in B.iterdir() if p.is_dir()],key=lambda p:int(p.name.split('_')[0]));schemas={}
 for name in names:
  for p in parts:
   x=p/name;f=pq.ParquetFile(x)
   if len(f.schema_arrow)>0:schemas[name]=f.schema_arrow;break
  assert name in schemas,name
 issues=[]
 for part in parts:
  empty=[]
  for name in names:
   x=part/name;f=pq.ParquetFile(x)
   if len(f.schema_arrow)==0:
    assert f.metadata.num_rows==0,(part,name);empty.append(name)
  if not empty:continue
  dest=OUT/part.name;dest.mkdir(parents=True)
  for name in names:
   src=part/name;target=dest/name
   if name in empty:
    schema=schemas[name];pq.write_table(pa.Table.from_arrays([pa.array([],type=f.type) for f in schema],schema=schema),target)
    assert pq.ParquetFile(target).metadata.num_rows==0 and pq.read_schema(target)==schema
    issues.append({'batch':part.name,'file':name,'original_sha256':sha(src),'original_rows':0,'replacement_sha256':sha(target),'replacement_rows':0,'reason':'DuckDB cannot read zero-column Parquet; typed zero-row equivalent only'})
   else:target.symlink_to(src.resolve())
 OUT.mkdir(exist_ok=True);manifest={'status':'PASS','batches_examined':len(parts),'typed_empty_files':issues,'source_values_modified':False};(OUT/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n');print('EMPTY_WITNESS_OVERLAYS',json.dumps(manifest),flush=True)
if __name__=='__main__':prepare()
