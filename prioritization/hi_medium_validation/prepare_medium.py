#!/usr/bin/env python3
"""HI-Medium isolated input, lossless compressed OCEL, and HI GFP adapters."""
import csv,hashlib,importlib.util,json,sys,time,types,os
from pathlib import Path
import duckdb,pandas as pd
R=Path(__file__).resolve().parents[2]; O=Path(__file__).resolve().parent;D=R/'data/amlworld';PRE=R/'outputs/amlworld_hi_medium_preflight_v1'
RAW=D/'HI-Medium_Trans.csv';AC=D/'HI-Medium_accounts.csv';PAT=D/'HI-Medium_Patterns.txt';START='2022-09-01 00:00:00';TARGET='2022-09-02 00:00:00';END='2022-09-28 15:59:00'
SOURCES=['src/account_event_ocel.py','src/gfp.py','src/gfp_account_features.py','src/fanin_context.py','src/e1_e3.py','src/ocpm_boundary_feasibility.py','src/ocpm_stream_batch_worker.py','src/build_ocpm_rich_features.py','src/short_cycles_target_candidates.py','src/cycle_generalized_context.py','src/cycle_execution_evidence.py','src/cycle_role_object_variant.py','src/typology_target_supervised_compare.py','src/overall_conditional_modules.py','src/gfp_account_projection_baseline.py']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def guard():
 if os.statvfs(O).f_bavail*os.statvfs(O).f_frsize<3*1024**3:raise RuntimeError('STOP: less than 3 GiB disk available; do not delete other results')
def frozen():
 c=json.loads((O/'CONTRACT.json').read_text());assert sha(O/'CONTRACT.json')==json.loads((O/'CONTRACT_SHA256.json').read_text())['CONTRACT.json']
 assert sha(Path(__file__))==c['adapter_sha256'];
 for p,h in c['source_sha256'].items():assert sha(R/p)==h,p
 return c
def freeze():
 assert not (O/'CONTRACT.json').exists();q=json.loads((PRE/'INPUT_INTEGRITY.json').read_text());assert q['stable_during_scan'] and q['transaction']['rows']==31898238 and q['transaction']['malformed_value_count']==q['transaction']['bad_label_count']==0 and q['transaction']['timestamp_max']=='2022/09/28 15:58'
 assert q['accounts']['rows']==q['accounts']['unique_qualified_accounts'] and q['accounts']['missing_keys']==0 and q['patterns']['parse_error_count']==0
 for p in (RAW,AC,PAT):assert sha(p)==q['source_sha256'][p.name]
 files=[RAW,AC,PAT]+[R/x for x in SOURCES]
 d={'status':'FROZEN_PRETRAIN_BEFORE_HI_MEDIUM_RESULTS','goal':'same HI-Small features and methodology, new dataset-specific fitted models, not pre-trained HI transfer; no LLM', 'dataset':'HI-Medium','window':{'warmup_start':START,'target_start':TARGET,'end_exclusive':END,'last_recorded_minute':'2022-09-28 15:58','qualification':'last archived timestamp plus one minute, not independently verified completeness in simulated world'},'features':'Overall G860 -> +2 flags -> +FI Context10 and Cycle Context11 -> +FI Process100 and Cycle Process12. Typology G860->FI Context10/Process100 or Cycle Context11/Process12. Reuse exact HI feature definitions.', 'labels':'Overall Is Laundering direct sender/receiver in target incl self; Fan-in documented fully observed exact-match pattern center; Cycle documented fully observed exact-match pattern participants; partial/unmatched cases UNKNOWN, never assume absent.', 'groups':'HI policy: entity-based groups, Cycle owner+shared structural routes+direct candidate TX; Overall union; Fan-in 5-fold, Cycle 4-fold, Overall 5-fold; fixed seed 20260807; if no binary classes do not tune seed', 'model':'same fixed XGB settings; fold-local class weighting; HI per-task missing policies; no hyperparameter tuning', 'K':'floor(0.05 * original task candidate count); also Overall fixed 3033, original selection exclusions preserved', 'format_adaptation':'OCEL 2.0 JSON losslessly gzip-compressed; same 334 event/objects/qualifiers, not new features; source graph derived in same pass; original uncompressed in-memory JSON semantics unchanged', 'budget':'30 GiB free initially; stop before free space below 3 GiB; monitor temporary space, never delete existing results or sample to fit', 'source_sha256':{str(p.relative_to(R)):sha(p) for p in files},'adapter_sha256':sha(Path(__file__)),'no_api':True,'no_old_outputs_modified':True,'limitations':'HI-Medium same simulator family, not assumed independent; training is new within-dataset OOF, retrospective group dependence persists'}
 save(O/'CONTRACT.json',d);save(O/'CONTRACT_SHA256.json',{'CONTRACT.json':sha(O/'CONTRACT.json')});print('CONTRACT FROZEN',flush=True)
def project():
 frozen();guard();out=O/'01_input';assert not out.exists();out.mkdir();t=time.monotonic();db=duckdb.connect();db.execute('SET threads=2');db.execute("SET memory_limit='8GB'");db.execute('SET preserve_insertion_order=true');db.execute("SET temp_directory='scratch/hi_medium_projection'")
 src="read_csv('"+str(RAW)+"',header=true,all_varchar=true,parallel=false,strict_mode=true)"
 base=f'''SELECT row_number() OVER ()+1 AS txid,* FROM {src}'''
 transform=f'''SELECT txid,"Timestamp" AS time,strptime("Timestamp",'%Y/%m/%d %H:%M') AS minute,cast(try_cast("From Bank" AS BIGINT) AS VARCHAR)||':'||"Account" AS source,cast(try_cast("To Bank" AS BIGINT) AS VARCHAR)||':'||"Account_1" AS target,try_cast("Amount Received" AS DOUBLE) received,"Receiving Currency" rcurrency,try_cast("Amount Paid" AS DOUBLE) paid,"Payment Currency" pcurrency,"Payment Format" format FROM ({base})'''
 outp=str(out/'transactions_projected.parquet');db.execute(f"COPY ({transform}) TO '{outp}' (FORMAT PARQUET, COMPRESSION ZSTD)");print('PROJECTED',round(time.monotonic()-t,1),flush=True);guard()
 side=str(out/'transaction_truth_evaluator_only.parquet');db.execute(f'''COPY (SELECT txid,CAST("Is Laundering" AS INTEGER) is_laundering FROM ({base})) TO '{side}' (FORMAT PARQUET, COMPRESSION ZSTD)''');guard()
 stats=db.execute('SELECT count(*),count(distinct txid),min(minute),max(minute),count(*) FILTER(WHERE source IS NULL OR target IS NULL OR received IS NULL OR paid IS NULL OR received<0 OR paid<0),count(*) FILTER(WHERE minute>=? AND minute<?),count(*) FILTER(WHERE minute>=? AND minute<?) FROM read_parquet(?)',[START,TARGET,TARGET,END,outp]).fetchone();assert (stats[0],stats[1],stats[4],stats[5],stats[6])==(31898238,31898238,0,4465985,27432253),stats
 assert db.execute('SELECT count(*) FROM read_parquet(?)',[side]).fetchone()[0]==stats[0]
 cal=db.execute('SELECT rcurrency,count(*),median(received) FROM read_parquet(?) WHERE minute>=? AND minute<? GROUP BY rcurrency ORDER BY rcurrency',[outp,START,TARGET]).fetchall();assert cal and all(cur and n>=100 and m>0 for cur,n,m in cal),cal
 save(out/'currency_policy.json',{'source':'HI-Medium first-day warmup received-currency medians','shared_transaction_transform':'log1p(received / received-currency 2022-09-01 median); not FX conversion','medians':{str(cur):{'n':int(n),'median_received':float(m)} for cur,n,m in cal}})
 # Verify identity against the raw CSV physical lines, including the last line.
 sample={2,3,4,10001,1048577,stats[0]+1};expected={}
 with RAW.open(newline='',encoding='utf8') as f:
  rd=csv.reader(f);next(rd)
  for line,row in enumerate(rd,start=2):
   if line in sample:expected[line]=row
 assert set(expected)==sample
 rawrows=db.execute(f'SELECT txid,"Timestamp","From Bank","Account","To Bank","Account_1","Amount Received","Receiving Currency","Amount Paid","Payment Currency","Payment Format","Is Laundering" FROM ({base}) WHERE txid IN ({",".join(map(str,sorted(sample)))})').fetchall()
 assert len(rawrows)==len(sample)
 for r in rawrows:assert [str(x) for x in r[1:]]==expected[r[0]],r[0]
 res={'rows':stats[0],'warmup_rows':stats[5],'target_rows':stats[6],'min_timestamp':str(stats[2]),'max_timestamp':str(stats[3]),'physical_csv_lines_checked':sorted(sample),'label_separate':True,'no_null_or_negative_inputs':True,'duration_sec':round(time.monotonic()-t,1)};save(out/'SUMMARY.json',res);save(out/'SHA256.json',{p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='SHA256.json'});print('PROJECT COMPLETE',json.dumps(res),flush=True)
def ocel():
 frozen();guard();inp=O/'01_input';h=json.loads((inp/'SHA256.json').read_text());assert all(sha(inp/x)==h[x] for x in ('transactions_projected.parquet','currency_policy.json'))
 p=R/'src/account_event_ocel.py';src=p.read_text();assert src.count('ocel_path = out / "account_event.jsonocel"')==1 and src.count('with ocel_path.open("xb") as handle:')==1
 src=src.replace('ocel_path = out / "account_event.jsonocel"','ocel_path = out / "account_event.jsonocel.gz"').replace('with ocel_path.open("xb") as handle:','with __import__("gzip").open(ocel_path, "xb", compresslevel=1) as handle:')
 mod=types.ModuleType('hi_medium_ocel');mod.__file__=str(p);exec(compile(src,str(p),'exec'),mod.__dict__);mod.SOURCE=inp/'transactions_projected.parquet';mod.ACCOUNTS=AC;mod.POLICY=inp/'currency_policy.json';mod.OBS_END=END
 orig=mod.event_from_record
 def event(row,ids):
  e=orig(row,ids)
  for a in e['attributes']:
   if a['name']=='source_file':a['value']='HI-Medium_Trans.csv'
  return e
 mod.event_from_record=event;save(O/'OCEL_ADAPTER.json',{'source_sha256':sha(p),'adapter_sha256':sha(Path(__file__)),'changes':['input and output paths','exclusive end','source_file attribute','gzip-compressed JSON output with identical logical contents'],'format':'gzip-compressed JSON OCEL 2.0'})
 sys.argv=[str(p),'--outdir',str(O/'02_ocel_graph'),'--start',START,'--end',END,'--batch-size','10000'];mod.main()
def gfp():
 frozen();guard();inp=O/'01_input';p=R/'src/gfp.py';spec=importlib.util.spec_from_file_location('hi_medium_gfp',p);mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod);mod.SOURCE=inp/'transactions_projected.parquet';mod.RAW=RAW;mod.ACCOUNTS=AC;mod.OBS_END=END
 save(O/'GFP_ADAPTER.json',{'source_sha256':sha(p),'adapter_sha256':sha(Path(__file__)),'modifications':'dataset paths and archive end only; all GFP windows, equal-minute batching and feature definitions unchanged','threads':12,'batch_size':2048,'max_rss_mib':98304})
 sys.argv=[str(p),'--scope','full','--outdir',str(O/'03_gfp'),'--threads','12','--batch-size','2048','--max-wall-seconds','86400','--max-rss-mib','98304'];mod.main()
if __name__=='__main__':
 actions={'freeze':freeze,'project':project,'ocel':ocel,'gfp':gfp};assert len(sys.argv)==2 and sys.argv[1] in actions;actions[sys.argv[1]]()
