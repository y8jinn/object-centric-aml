#!/usr/bin/env python3
"""Label-blind LI structural candidates using frozen HI criteria."""
import hashlib,json,sys,time,types
from pathlib import Path
import duckdb
R=Path(__file__).resolve().parents[1];O=R/'outputs/amlworld_li_small_validation_v1';G=O/'02_ocel_graph/transaction_edges.parquet';START='2022-09-02 00:00:00';END='2022-09-17 15:29:00'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def verify():
 c=json.loads((O/'CONTRACT.json').read_text());assert sha(O/'CONTRACT.json')==json.loads((O/'CONTRACT_SHA256.json').read_text())['CONTRACT.json'];m=json.loads((G.parent/'manifest.json').read_text());assert sha(G)==m['graph_sha256'] and m['event_count']==m['graph_edge_count']==6924049
def fanin():
 verify();out=O/'04_fanin_candidates';assert not out.exists();out.mkdir();db=duckdb.connect();db.execute('SET threads=2');db.execute("SET memory_limit='3GB'");df=db.execute('''SELECT target account_id,count(*) nonself_inbound_count,count(DISTINCT source) distinct_sender_count FROM read_parquet(?) WHERE minute>=? AND minute<? AND source<>target GROUP BY target HAVING count(DISTINCT source)>=3 ORDER BY target''',[str(G),START,END]).df();assert df.account_id.is_unique;df.insert(0,'candidate_id','FI|'+df.account_id);df.to_parquet(out/'FANIN_CANDIDATES.parquet',index=False);d={'label_blind':True,'candidate_rule':'target-window nonself inbound, >=3 distinct senders','accounts':len(df),'graph_sha256':sha(G),'candidate_sha256':sha(out/'FANIN_CANDIDATES.parquet')};(out/'SUMMARY.json').write_text(json.dumps(d,indent=2)+'\n');print(json.dumps(d,indent=2),flush=True)
def cycle():
 verify();src=R/'src/short_cycles_target_candidates.py';text=src.read_text();assert text.count('2022-09-18 16:19')==2;text=text.replace('2022-09-18 16:19','2022-09-17 15:29');mod=types.ModuleType('li_655');mod.__file__=str(src);mod.__name__='li_655';exec(compile(text,str(src),'exec'),mod.__dict__);mod.G=G;mod.O=O/'05_shortcycles';manifest={'original_script_sha256':sha(src),'adapter_sha256':sha(Path(__file__)),'adaptation':'only graph path, output directory and exclusive end date; same exact 2/3-hop enumeration','same_algorithm':True};(O/'CYCLE_CANDIDATE_ADAPTER.json').write_text(json.dumps(manifest,indent=2)+'\n');mod.main()
if __name__=='__main__':
 if sys.argv[1:]==['fanin']:fanin()
 elif sys.argv[1:]==['cycle']:cycle()
 else:raise SystemExit('fanin | cycle')
