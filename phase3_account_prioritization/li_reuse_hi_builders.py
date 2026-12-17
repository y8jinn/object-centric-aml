#!/usr/bin/env python3
"""Run retained HI builders with LI-specific inputs and frozen date/count guards."""
import hashlib,json,runpy,sys,types
from pathlib import Path
import duckdb,pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'outputs/amlworld_li_small_validation_v1';G=O/'02_ocel_graph/transaction_edges.parquet';TARGET='2022-09-02 00:00:00';END='2022-09-17 15:29:00'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def replacement(s,a,b):assert s.count(a)==1,(a,s.count(a));return s.replace(a,b)
def compile_source(p,src):
 m=types.ModuleType('li_reused_builder');m.__file__=str(p);m.__name__='li_reused_builder';exec(compile(src,str(p),'exec'),m.__dict__);return m
def gfp_account():
 p=R/'src/gfp_account_features.py';s=p.read_text();s=replacement(s,"end != '2022-09-18 16:19:00'",f"end != '{END}'");m=compile_source(p,s);m.SOURCE_DIR=O/'03_gfp/full';out=O/'09_account_gfp';assert not out.exists();res=m.build(out,8);print(json.dumps({'account_rows':res['account_rows'],'features':res['feature_count'],'target_rows':res['input_target_rows_used'],'output_sha256':res['output_sha256']},indent=2),flush=True)
def fanin_context():
 fan=pd.read_parquet(O/'04_fanin_candidates/FANIN_CANDIDATES.parquet');base=O/'09_fanin_base';assert not base.exists();base.mkdir();c=fan[['candidate_id','account_id']].copy();c['typology']='fan_in';c['observation_start']=pd.Timestamp(TARGET);c['observation_end']=pd.Timestamp(END);c.to_parquet(base/'candidates.parquet',index=False);(base/'manifest.json').write_text(json.dumps({'candidate_file_sha256':sha(base/'candidates.parquet')})+'\n');db=duckdb.connect();db.execute('SET threads=2');db.register('c',c[['account_id']]);incoming=db.execute('''SELECT count(*) FROM read_parquet(?) e JOIN c ON e.target=c.account_id WHERE e.source<>e.target AND e.minute>=? AND e.minute<?''',[str(G),TARGET,END]).fetchone()[0];p=R/'src/fanin_context.py';s=p.read_text();s=replacement(s,'graph_meta[\'graph_edge_count\']!=5078345',"graph_meta['graph_edge_count']!=6924049");s=replacement(s,'len(candidates)!=60663',f'len(candidates)!={len(c)}');s=replacement(s,'len(inbound)!=1293733',f'len(inbound)!={incoming}');m=compile_source(p,s);m.BASE=base;m.GRAPH=G;m.CURRENCY=O/'01_input_v2/currency_policy.json';m.END=pd.Timestamp(END);meta={'source_sha256':sha(p),'adapter_sha256':sha(Path(__file__)),'adaptation':'input/output paths, LI graph/account counts, end and independently counted inbound scope guards only; episode and context functions unchanged','candidate_accounts':len(c),'inbound_count':incoming};(O/'FANIN_CONTEXT_ADAPTER.json').write_text(json.dumps(meta,indent=2)+'\n');sys.argv=[str(p),'--outdir',str(O/'10_fanin_context')];m.main()
if __name__=='__main__':
 if sys.argv[1:]==['gfp_account']:gfp_account()
 elif sys.argv[1:]==['fanin_context']:fanin_context()
 else:raise SystemExit('gfp_account | fanin_context')
