#!/usr/bin/env python3
"""LI-Small isolated adapter preserving frozen HI-Small semantics."""
import csv,hashlib,importlib.util,json,os,sys,time
from pathlib import Path
import duckdb
R=Path(__file__).resolve().parents[1];D=R/'data/amlworld';O=R/'outputs/amlworld_li_small_validation_v1';RAW=D/'LI-Small_Trans.csv';AC=D/'LI-Small_accounts.csv';PAT=D/'LI-Small_Patterns.txt';START='2022-09-01 00:00:00';TARGET='2022-09-02 00:00:00';END='2022-09-17 15:29:00'
SCRIPTS=['src/account_event_ocel.py','src/gfp.py','src/gfp_account_features.py','src/fanin_context.py','src/exact_ocpm_structure.py','src/ocpm_boundary_feasibility.py','src/build_ocpm_rich_features.py','src/cycle_generalized_context.py','src/cycle_execution_evidence.py','src/cycle_role_object_variant.py','src/overall_conditional_modules.py','src/gfp_account_projection_baseline.py']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def frozen():
 c=json.loads((O/'CONTRACT.json').read_text());assert sha(O/'CONTRACT.json')==json.loads((O/'CONTRACT_SHA256.json').read_text())['CONTRACT.json'];assert sha(Path(__file__))==c['adapter_sha256']
 for p,h in c['source_sha256'].items():assert sha(R/p)==h,p
 return c
def freeze():
 assert not O.exists();assert all(x.exists() for x in [RAW,AC,PAT]);O.mkdir(mode=0o700)
 files=[RAW,AC,PAT]+[R/s for s in SCRIPTS];d={'status':'FROZEN_BEFORE_LI_MODEL_OUTCOMES','goal':'LI-Small analogue of existing HI-Small overall conditional modules and FAN-IN/CYCLE typology candidate evaluation; no LLM','dataset':'LI-Small','source_time_semantics':'source is naive minute, original row number used as physical TX identity; equal minutes unordered','window':{'warmup_start':START,'target_start':TARGET,'end_exclusive':END,'last_recorded_minute':'2022-09-17 15:28','coverage_note':'End is last observed source timestamp + 1 minute; archive alone cannot prove observation coverage in the unobserved world.'},'features':'reuse unchanged HI algorithms and column definitions; 860 GFP; FI context10/process 18+82; cycle context11/process12; distinguish applicability and missing','labels':'overall direct sender/receiver participation on positive transaction; FI documented fully-in-window pattern central receiver; Cycle documented fully-in-window pattern participants; partially observed UNKNOWN; candidate/feature creation label-blind','folds':'preserve policy, not old HI assignments: same-owner + frozen type-group constraints; use fixed seed 20260807; report fold feasibility and group-sharing; no score-driven split tuning','time_cutoff':'same one-day calibration/warmup, full observed LI archive, no extrapolation after last observed minute','limitations':'LI-Small is a separate dataset, but simulator independence and no shared generating scenario are unverified; no model results tuned on LI labels','source_sha256':{str(p.relative_to(R)):sha(p) for p in files},'adapter_sha256':sha(Path(__file__)),'api_calls':0,'existing_HI_frozen_results_unchanged':True}
 save(O/'CONTRACT.json',d);save(O/'CONTRACT_SHA256.json',{'CONTRACT.json':sha(O/'CONTRACT.json')});print('LI source and analytic contract frozen',flush=True)
def project():
 frozen();t=time.monotonic();out=O/'01_input_v2';assert not out.exists();out.mkdir();db=duckdb.connect();db.execute('SET threads=2');db.execute("SET memory_limit='4GB'");db.execute('SET preserve_insertion_order=true');db.execute('PRAGMA disable_progress_bar');
 db.execute("""CREATE TEMP TABLE raw AS SELECT row_number() OVER ()+1 AS txid,* FROM read_csv(?,all_varchar=true,parallel=false)""",[str(RAW)])
 stats=db.execute('SELECT count(*),min("Timestamp"),max("Timestamp"),count(*) FILTER(WHERE "Is Laundering" NOT IN (\'0\',\'1\') OR "Is Laundering" IS NULL) FROM raw').fetchone();assert stats[0]==6924049 and stats[1]=='2022/09/01 00:00' and stats[2]=='2022/09/17 15:28' and stats[3]==0,stats
 # Project only source semantics into features, with labels in an evaluator-only sidecar.
 db.execute("""CREATE TEMP TABLE tx AS SELECT txid,"Timestamp" AS time,strptime("Timestamp",'%Y/%m/%d %H:%M') AS minute,CAST(CAST("From Bank" AS BIGINT) AS VARCHAR)||':'||"Account" AS source,CAST(CAST("To Bank" AS BIGINT) AS VARCHAR)||':'||"Account_1" AS target,CAST("Amount Received" AS DOUBLE) received,"Receiving Currency" rcurrency,CAST("Amount Paid" AS DOUBLE) paid,"Payment Currency" pcurrency,"Payment Format" format FROM raw""")
 check=db.execute('SELECT count(*),count(DISTINCT txid),count(*) FILTER(WHERE minute IS NULL OR source IS NULL OR target IS NULL OR received IS NULL OR paid IS NULL OR received<0 OR paid<0) FROM tx').fetchone();assert check==(stats[0],stats[0],0),check
 # Cross-check chosen physical lines against the original CSV reader, not just a reordered dataframe.
 sample={2,3,4,10001,1048577,stats[0]+1}; expected={}
 with RAW.open(newline='',encoding='utf-8') as f:
  rd=csv.reader(f);next(rd)
  for line,row in enumerate(rd,start=2):
   if line in sample:expected[line]=row
 assert len(expected)==len(sample)
 actual=db.execute('SELECT * FROM raw WHERE txid IN ('+','.join(map(str,sorted(sample)))+')').fetchall()
 for row in actual:assert [str(v) for v in row[1:]]==expected[int(row[0])],row[0]
 q=lambda x:"'"+str(x).replace("'","''")+"'";db.execute('COPY tx TO '+q(out/'transactions_projected.parquet')+' (FORMAT PARQUET, COMPRESSION ZSTD)');db.execute('COPY (SELECT txid,CAST("Is Laundering" AS INTEGER) is_laundering FROM raw) TO '+q(out/'transaction_truth_evaluator_only.parquet')+' (FORMAT PARQUET, COMPRESSION ZSTD)')
 cal=db.execute('SELECT rcurrency,count(*),median(received) FROM tx WHERE minute>=? AND minute<? GROUP BY rcurrency ORDER BY rcurrency',[START,TARGET]).fetchall();assert cal and all(n>=100 and m>0 for _,n,m in cal),cal
 policy={'source':'LI-Small, 2022-09-01 received currency medians','shared_transaction_transform':'log1p(received / received-currency 2022-09-01 median); not FX conversion','medians':{str(cur):{'n':int(n),'median_received':float(m)} for cur,n,m in cal}}
 save(out/'currency_policy.json',policy)
 counts=db.execute('SELECT count(*) FILTER(WHERE minute>=? AND minute<?),count(*) FILTER(WHERE minute>=? AND minute<?) FROM tx',[START,TARGET,TARGET,END]).fetchone();assert sum(counts)==stats[0]
 result={'transactions':stats[0],'min_timestamp':stats[1],'max_timestamp':stats[2],'warmup_tx':counts[0],'target_tx':counts[1],'physical_row_sample_verified':sorted(sample),'currency_counts':len(cal),'invalid_rows':check[2],'source_identity':'txid = 1-based physical CSV line, header line 1','label_separate':True,'seconds':round(time.monotonic()-t,2)};save(out/'SUMMARY.json',result);save(out/'SHA256.json',{p.name:sha(p) for p in out.iterdir() if p.is_file()});print(json.dumps(result,indent=2),flush=True)
def ocel():
 frozen();src=O/'01_input_v2';v=json.loads((src/'SHA256.json').read_text())
 for n in ('transactions_projected.parquet','currency_policy.json'):assert sha(src/n)==v[n]
 p=R/'src/account_event_ocel.py';spec=importlib.util.spec_from_file_location('li_ocel334',p);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);mod.SOURCE=src/'transactions_projected.parquet';mod.ACCOUNTS=AC;mod.POLICY=src/'currency_policy.json';mod.OBS_END=END
 orig=mod.event_from_record
 def event(row,ids):
  e=orig(row,ids)
  for a in e['attributes']:
   if a['name']=='source_file':a['value']='LI-Small_Trans.csv'
  return e
 mod.event_from_record=event;out=O/'02_ocel_graph';assert not out.exists();sys.argv=[str(p),'--outdir',str(out),'--start',START,'--end',END,'--batch-size','10000'];mod.main()
if __name__=='__main__':
 if sys.argv[1:]==['freeze']:freeze()
 elif sys.argv[1:]==['project']:project()
 elif sys.argv[1:]==['ocel']:ocel()
 else:raise SystemExit('freeze | project | ocel')
