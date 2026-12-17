#!/usr/bin/env python3
"""Invoke original E1–E3 algorithm with LI-only constants and candidate guards."""
import hashlib,json,types,time
from pathlib import Path
import duckdb,pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'outputs/amlworld_li_small_validation_v1';BASE=O/'09_fanin_base';G=O/'02_ocel_graph/transaction_edges.parquet';FI=O/'10_fanin_context/fi_episode_tx_evidence.parquet';CTX=O/'10_fanin_context';OUT=O/'14_fanin_e123';SRC=R/'src/e1_e3.py'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 assert not OUT.exists();OUT.mkdir();c=pd.read_parquet(BASE/'candidates.parquet');fi=pd.read_parquet(FI);n=len(c);an=len(fi);assert n==82865 and fi.txid.is_unique and fi.account_id.nunique()==n;split=c[['account_id','candidate_id']].copy();split['validation_fold']=1;split['group_id']=split.account_id;sp=OUT/'LABEL_FREE_PLACEHOLDER_SPLIT.parquet';split.to_parquet(sp,index=False)
 text=SRC.read_text();replacements={'2022-09-18 16:19:00':'2022-09-17 15:29:00','518581':'712688','5078345':'6924049','60663':str(n),'381083':str(an)}
 for a,b in replacements.items():assert a in text,a;text=text.replace(a,b)
 m=types.ModuleType('li_e123_465');m.__file__=str(SRC);m.__name__='li_e123_465';exec(compile(text,str(SRC),'exec'),m.__dict__);m.GRAPH=G;m.SRC_ACCT=R/'data/amlworld/LI-Small_accounts.csv';m.P3=BASE;m.SPLIT=sp;m.FI=FI;m.CONTEXT=CTX;m.END='2022-09-17 15:29:00';meta={'source_sha256':sha(SRC),'adapter_sha256':sha(Path(__file__)),'replacements':replacements,'same_feature_functions':True,'split':'metadata-only fixed label-free fold 1; features do not use fold','labels_or_patterns_read':False,'graph_sha256':sha(G),'anchor_evidence_sha256':sha(FI)};(OUT/'ADAPTER.json').write_text(json.dumps(meta,indent=2)+'\n');db=duckdb.connect();m.calculate(db,OUT);db.close();print('LI E1-E3 COMPLETE',flush=True)
if __name__=='__main__':main()
