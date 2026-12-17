#!/usr/bin/env python3
"""HI-Medium read-only source integrity check, no training or modifications to source."""
from pathlib import Path
from collections import Counter
import csv,hashlib,json,time
import duckdb
R=Path(__file__).resolve().parents[2]; O=Path(__file__).resolve().parent; D=R/'data/amlworld'
paths=[D/'HI-Medium_Trans.csv',D/'HI-Medium_accounts.csv',D/'HI-Medium_Patterns.txt']; start=time.monotonic()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()
sizes_before={p.name:[p.stat().st_size,p.stat().st_mtime_ns] for p in paths}
last={}
for p in paths:
 with p.open('rb') as f:
  f.seek(max(0,p.stat().st_size-65536));b=f.read()
 line=b.splitlines()[-1].decode('utf8');last[p.name]={'trailing_newline':b.endswith(b'\n'),'last_line_field_count':len(next(csv.reader([line]))),'last_line_prefix':line[:80]}
db=duckdb.connect();db.execute('SET threads=2');db.execute("SET memory_limit='3GB'");db.execute("SET temp_directory='scratch/hi_medium_preflight_duckdb'")
tx=str(paths[0]).replace("'","''"); ac=str(paths[1]).replace("'","''")
query=f'''SELECT count(*) n,min("Timestamp") min_time,max("Timestamp") max_time,
 count(*) FILTER (WHERE "Timestamp">='2022/09/01 00:00' AND "Timestamp"<'2022/09/02 00:00') warmup,
 count(*) FILTER (WHERE "Timestamp">='2022/09/02 00:00') target,
 count(*) FILTER (WHERE "Is Laundering" NOT IN ('0','1') OR "Is Laundering" IS NULL) bad_label,
 count(*) FILTER (WHERE try_strptime("Timestamp",'%Y/%m/%d %H:%M') IS NULL OR try_cast("Amount Received" AS DOUBLE) IS NULL OR try_cast("Amount Paid" AS DOUBLE) IS NULL OR try_cast("From Bank" AS BIGINT) IS NULL OR try_cast("To Bank" AS BIGINT) IS NULL OR "Account" IS NULL OR "Account_1" IS NULL) malformed
 FROM read_csv('{tx}',header=true,all_varchar=true,parallel=false,strict_mode=true)'''
row=db.execute(query).fetchone();keys=['rows','timestamp_min','timestamp_max','warmup_rows','target_rows','bad_label_count','malformed_value_count'];stats=dict(zip(keys,row));print('TX',stats,flush=True)
row=db.execute(f'''SELECT count(*),count(distinct CAST(try_cast("Bank ID" AS BIGINT) AS VARCHAR)||':'||"Account Number"),count(distinct "Entity ID"),count(*) FILTER(WHERE try_cast("Bank ID" AS BIGINT) IS NULL OR "Account Number" IS NULL OR "Entity ID" IS NULL) FROM read_csv('{ac}',header=true,all_varchar=true,parallel=false,strict_mode=true)''').fetchone();accounts=dict(zip(['rows','unique_qualified_accounts','unique_entities','missing_keys'],row));print('ACCOUNTS',accounts,flush=True)
patterns=Counter();ptimes=[];stack=[];errors=[];patternrows=0
with paths[2].open(encoding='utf8',newline='') as f:
 for i,line in enumerate(f,1):
  line=line.strip()
  if line.startswith('BEGIN LAUNDERING ATTEMPT - '):
   if stack:errors.append(['nested',i])
   typ=line.split(' - ',1)[1].split(':',1)[0].strip();stack.append(typ);patterns[typ]+=1
  elif line.startswith('END LAUNDERING ATTEMPT - '):
   typ=line.split(' - ',1)[1].split(':',1)[0].strip()
   if not stack or stack.pop()!=typ:errors.append(['end_mismatch',i,typ])
  elif line:
   r=next(csv.reader([line]));patternrows+=1
   if len(r)!=11 or not stack:errors.append(['row_format',i,len(r)])
   if len(r):ptimes.append(r[0])
if stack:errors.append(['unclosed',stack])
ps={'blocks_by_type':dict(patterns),'rows':patternrows,'min_timestamp':min(ptimes) if ptimes else None,'max_timestamp':max(ptimes) if ptimes else None,'rows_later_than_ledger_max':sum(t>stats['timestamp_max'] for t in ptimes),'parse_errors':errors[:30],'parse_error_count':len(errors)}
print('PATTERNS',ps,flush=True)
hashes={p.name:sha(p) for p in paths};sizes_after={p.name:[p.stat().st_size,p.stat().st_mtime_ns] for p in paths}
result={'transaction':stats,'accounts':accounts,'patterns':ps,'last_lines':last,'stable_during_scan':sizes_before==sizes_after,'source_size_and_mtime_ns':sizes_after,'source_sha256':hashes,'note':'Syntax and coverage evidence only; complete source cannot be proved without trusted original size/hash. Pattern reconciliation is a separate step.','elapsed_sec':round(time.monotonic()-start,2)}
(O/'INPUT_INTEGRITY.json').write_text(json.dumps(result,indent=2)+'\n');print('RESULT',json.dumps(result,indent=2),flush=True)
