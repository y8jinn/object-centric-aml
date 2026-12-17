#!/usr/bin/env python3
"""Preserve the failed partial Rich stage before starting equivalent streaming."""
from pathlib import Path
import hashlib,json
O=Path(__file__).resolve().parent;dest=O/'17_fanin_rich_v2_memory_recovery';archive=O/'FAILED_RICH_DISK_RESERVE_ARCHIVE';out=O/'RICH_STREAM_RECOVERY_READY.json'
assert not out.exists() and not archive.exists()
s=json.loads((O/'PROMOTED_CONTINUATION_STATUS.json').read_text());assert s['state']=='STOPPED' and 'DISK_RESERVE' in s['reason'];assert json.loads((O/'STOPPED_RICH_TEMP_CLEANUP.json').read_text())['state']=='PASS';assert json.loads((O/'RICH_LINKS_VIEW_TEST.json').read_text())['status']=='PASS';assert dest.is_dir() and not (dest/'EXTRA_FEATURES_82.parquet').exists()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
r={'status':'PREPARED','failed_stage_sha256':sha(O/'PROMOTED_CONTINUATION_STATUS.json'),'test_sha256':sha(O/'RICH_LINKS_VIEW_TEST.json'),'cleanup_manifest_sha256':sha(O/'STOPPED_RICH_TEMP_CLEANUP.json'),'partial_files':{p.name:sha(p) for p in dest.iterdir() if p.is_file()},'change':'same source SELECT as streaming view, no modification of feature definitions or witnesses','original_resources':'4GB then 48GB; streaming recovery 96GB with process 128GB guard'};out.write_text(json.dumps(r,indent=2)+'\n');archive.mkdir();dest.rename(archive/dest.name);r.update(status='PASS',archive=str(archive/dest.name));out.write_text(json.dumps(r,indent=2)+'\n');print('RICH_STREAM_READY',flush=True)
