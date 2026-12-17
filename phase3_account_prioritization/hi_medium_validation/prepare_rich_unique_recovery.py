#!/usr/bin/env python3
"""Preserve failed streamed Rich stage before unique-anchor recovery."""
from pathlib import Path
import hashlib,json
O=Path(__file__).resolve().parent;dest=O/'17_fanin_rich_v2_memory_recovery';archive=O/'FAILED_RICH_STREAM_MEMORY_ARCHIVE';out=O/'RICH_UNIQUE_RECOVERY_READY.json';assert not archive.exists() and not out.exists()
s=json.loads((O/'STREAM_CONTINUATION_STATUS.json').read_text());assert s['state']=='STOPPED' and 'fanin_rich_stream' in s['reason'];assert 'OutOfMemoryException' in (O/'stream_continuation_fanin_rich_stream.log').read_text();assert json.loads((O/'OUTBOUND_UNIQUENESS_VALIDATION.json').read_text())['status']=='PASS';assert json.loads((O/'RICH_UNIQUE_ANCHOR_COUNT_TEST.json').read_text())['status']=='PASS';assert dest.is_dir() and not (dest/'EXTRA_FEATURES_82.parquet').exists()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
d={'status':'PREPARED','failed_stage_sha256':sha(O/'STREAM_CONTINUATION_STATUS.json'),'failed_log_sha256':sha(O/'stream_continuation_fanin_rich_stream.log'),'uniqueness_sha256':sha(O/'OUTBOUND_UNIQUENESS_VALIDATION.json'),'test_sha256':sha(O/'RICH_UNIQUE_ANCHOR_COUNT_TEST.json'),'partial_files':{p.name:sha(p) for p in dest.iterdir() if p.is_file()},'change':'same per-output group formulas; count(*) equals distinct anchor count by full-list uniqueness; retain all TX and NULL','duckdb_memory':'160GB, bounded 192GiB process'};out.write_text(json.dumps(d,indent=2)+'\n');archive.mkdir();dest.rename(archive/dest.name);d.update(status='PASS',archive=str(archive/dest.name));out.write_text(json.dumps(d,indent=2)+'\n');print('RICH_UNIQUE_READY',flush=True)
