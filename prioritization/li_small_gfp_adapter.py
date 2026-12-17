#!/usr/bin/env python3
"""Call frozen HI GFP implementation with LI paths and observed end only."""
import hashlib,importlib.util,json,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'outputs/amlworld_li_small_validation_v1';INPUT=O/'01_input_v2';p=R/'src/gfp.py'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
contract=json.loads((O/'CONTRACT.json').read_text());assert sha(O/'CONTRACT.json')==json.loads((O/'CONTRACT_SHA256.json').read_text())['CONTRACT.json'];assert sha(p)==contract['source_sha256'][str(p.relative_to(R))]
h=json.loads((INPUT/'SHA256.json').read_text());assert sha(INPUT/'transactions_projected.parquet')==h['transactions_projected.parquet'];assert sha(R/'data/amlworld/LI-Small_accounts.csv')==contract['source_sha256']['data/amlworld/LI-Small_accounts.csv'];assert sha(R/'data/amlworld/LI-Small_Trans.csv')==contract['source_sha256']['data/amlworld/LI-Small_Trans.csv']
s=importlib.util.spec_from_file_location('li_gfp_332',p);mod=importlib.util.module_from_spec(s);s.loader.exec_module(mod);mod.SOURCE=INPUT/'transactions_projected.parquet';mod.RAW=R/'data/amlworld/LI-Small_Trans.csv';mod.ACCOUNTS=R/'data/amlworld/LI-Small_accounts.csv';mod.OBS_END='2022-09-17 15:29'
meta={'implementation':'existing 332 module unchanged; override only LI SOURCE RAW ACCOUNTS OBS_END and output arguments','adapter_sha256':sha(Path(__file__)),'baseline_script_sha256':sha(p),'same_GFP_rolling_windows_and_batch':True,'threads':12,'max_wall_seconds':86400,'max_rss_mib':49152,'batch_size':2048};out=O/'03_gfp';assert not out.exists();(O/'GFP_ADAPTER.json').write_text(json.dumps(meta,indent=2)+'\n')
sys.argv=[str(p),'--scope','full','--outdir',str(out),'--threads','12','--batch-size','2048','--max-wall-seconds','86400','--max-rss-mib','49152'];mod.main()
