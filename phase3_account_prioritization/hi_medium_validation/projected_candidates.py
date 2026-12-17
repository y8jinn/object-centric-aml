#!/usr/bin/env python3
"""Original HI candidate definitions on source projection while OCEL is writing.

The OCEL builder copies timestamp/source/target unchanged; verify full graph
parity separately before using these cohorts as final evaluation inputs.
"""
import hashlib,json,sys,time,types
from pathlib import Path
import duckdb
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent;P=O/'01_input/transactions_projected.parquet';START='2022-09-02 00:00:00';END='2022-09-28 15:59:00'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
assert sha(P)==json.loads((O/'01_input/SHA256.json').read_text())['transactions_projected.parquet']
def fanin():
 out=O/'04_fanin_candidates';assert not out.exists();t=time.monotonic();db=duckdb.connect();db.execute('SET threads=2');db.execute("SET memory_limit='6GB'")
 df=db.execute('''SELECT target account_id,count(*) nonself_inbound_count,count(DISTINCT source) distinct_sender_count FROM read_parquet(?) WHERE minute>=? AND minute<? AND source<>target GROUP BY target HAVING count(DISTINCT source)>=3 ORDER BY target''',[str(P),START,END]).df();assert df.account_id.is_unique;df.insert(0,'candidate_id','FI|'+df.account_id);out.mkdir();df.to_parquet(out/'FANIN_CANDIDATES.parquet',index=False)
 result={'status':'LABEL_BLIND_PROVISIONAL_UNTIL_OCEL_GRAPH_PARITY','candidate_rule':'target-window nonself inbound from >=3 distinct sender accounts; identical to HI src/341','candidate_accounts':len(df),'source_projection_sha256':sha(P),'candidate_sha256':sha(out/'FANIN_CANDIDATES.parquet'),'labels_used':False,'seconds':round(time.monotonic()-t,1)};(out/'SUMMARY.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
def cycle():
 src=R/'src/short_cycles_target_candidates.py';text=src.read_text();assert text.count('2022-09-18 16:19')==2;text=text.replace('2022-09-18 16:19','2022-09-28 15:59');m=types.ModuleType('medium_655');m.__file__=str(src);m.__name__='medium_655';exec(compile(text,str(src),'exec'),m.__dict__);m.G=P;m.O=O/'05_shortcycles';assert not m.O.exists();m.main()
 meta={'status':'LABEL_BLIND_PROVISIONAL_UNTIL_OCEL_GRAPH_PARITY','original_src':str(src.relative_to(R)),'original_sha256':sha(src),'source_projection_sha256':sha(P),'changes':['graph input uses equivalent source projection pending full graph parity','end boundary follows HI-Medium archive'],'same_cycle_enumeration':True,'labels_used':False};(O/'CYCLE_PROJECTION_ADAPTER.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':assert len(sys.argv)==2 and sys.argv[1] in ('fanin','cycle');{'fanin':fanin,'cycle':cycle}[sys.argv[1]]()
