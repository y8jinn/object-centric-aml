#!/usr/bin/env python3
"""Frozen LI labels and cohort, using exact original 11-field pattern matching."""
import csv,hashlib,json,sys,time
from collections import Counter,defaultdict
from pathlib import Path
import duckdb,numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'outputs/amlworld_li_small_validation_v1';G=O/'02_ocel_graph/transaction_edges.parquet';Y=O/'01_input_v2/transaction_truth_evaluator_only.parquet';RAW=R/'data/amlworld/LI-Small_Trans.csv';PAT=R/'data/amlworld/LI-Small_Patterns.txt';START=pd.Timestamp('2022-09-02');END=pd.Timestamp('2022-09-17 15:29')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def acct(bank,num):return (bank.lstrip('0') or '0')+':'+num
def cohort():
 out=O/'06_cohort';assert not out.exists();out.mkdir();fi=pd.read_parquet(O/'04_fanin_candidates/FANIN_CANDIDATES.parquet');rt=pd.read_parquet(O/'05_shortcycles/ROUTES.parquet');mm=pd.read_parquet(O/'05_shortcycles/MEMBERS.parquet');cy=mm[mm.route_id.isin(set(rt.loc[rt.hop.eq(3),'route_id']))].account_id.drop_duplicates();db=duckdb.connect();db.execute('SET threads=2');db.execute("SET memory_limit='3GB'");a=db.execute('''SELECT DISTINCT account_id FROM (SELECT source account_id FROM read_parquet(?) WHERE minute>=? AND minute<? UNION ALL SELECT target account_id FROM read_parquet(?) WHERE minute>=? AND minute<?) ORDER BY account_id''',[str(G),START,END,str(G),START,END]).df();assert a.account_id.is_unique;a['fanin']=a.account_id.isin(set(fi.account_id));a['cycle3']=a.account_id.isin(set(cy));assert a.fanin.sum()==len(fi) and a.cycle3.sum()==len(cy);a.to_parquet(out/'COHORT_LABEL_FREE.parquet',index=False);res={'active_accounts':len(a),'fanin':int(a.fanin.sum()),'cycle3':int(a.cycle3.sum()),'both':int((a.fanin&a.cycle3).sum()),'neither':int((~a.fanin&~a.cycle3).sum()),'labels_used':False,'source_graph_sha256':sha(G)};save(out/'SUMMARY.json',res);save(out/'SHA256.json',{p.name:sha(p) for p in out.iterdir() if p.is_file()});print(json.dumps(res,indent=2),flush=True)
def truth():
 out=O/'07_truth_v2';assert not out.exists();out.mkdir();ch=json.loads((O/'06_cohort/SHA256.json').read_text());assert sha(O/'06_cohort/COHORT_LABEL_FREE.parquet')==ch['COHORT_LABEL_FREE.parquet'];cohort=pd.read_parquet(O/'06_cohort/COHORT_LABEL_FREE.parquet');patterns=[];active=None;rows=[]
 with PAT.open(newline='') as f:
  for line_no,line in enumerate(f,1):
   s=line.strip()
   if not s:continue
   if s.startswith('BEGIN LAUNDERING ATTEMPT'):
    assert active is None;active={'pattern_id':len(patterns)+1,'header':s,'rows':[]}
   elif s.startswith('END LAUNDERING ATTEMPT'):
    assert active is not None;patterns.append(active);active=None
   else:
    assert active is not None;r=tuple(next(csv.reader([line])));assert len(r)==11;active['rows'].append((line_no,r));rows.append((active['pattern_id'],line_no,r))
 assert active is None;lookup=defaultdict(list)
 for pid,line,row in rows:lookup[row].append((pid,line))
 matches=defaultdict(list)
 with RAW.open(newline='') as f:
  rd=csv.reader(f);header=next(rd);assert len(header)==11 and header[-1]=='Is Laundering'
  for txid,row in enumerate(rd,2):
   k=tuple(row)
   if k in lookup:matches[k].append(txid)
 mapped=[]
 for pid,line,row in rows:
  found=matches.get(row,[]);status='EXACT_UNIQUE' if len(lookup[row])==1 and len(found)==1 else ('NO_MATCH' if not found else 'AMBIGUOUS');mapped.append({'pattern_id':pid,'pattern_line':line,'status':status,'txid':found[0] if status=='EXACT_UNIQUE' else None,'source':acct(row[1],row[2]),'target':acct(row[3],row[4]),'minute':pd.to_datetime(row[0],format='%Y/%m/%d %H:%M'),'pattern_type':patterns[pid-1]['header'].split(' - ',1)[1].split(':',1)[0].strip().upper()})
 m=pd.DataFrame(mapped);m['txid']=m.txid.astype('Int64');m.to_parquet(out/'PATTERN_TX_MATCHES.parquet',index=False);block=[]
 for b in patterns:
  z=m[m.pattern_id.eq(b['pattern_id'])].sort_values('pattern_line');typ=z.pattern_type.iloc[0] if len(z) else None;fully=bool(len(z) and ((z.minute>=START)&(z.minute<END)).all());overlap=bool(len(z) and ((z.minute>=START)&(z.minute<END)).any());exact=bool(len(z) and z.status.eq('EXACT_UNIQUE').all());sources=z.source.tolist();targets=z.target.tolist();cycle=bool(len(z)>=2 and all(targets[i]==sources[(i+1)%len(z)] for i in range(len(z))) and len(set(sources))==len(sources));center=z.target.iloc[0] if len(z) and z.target.nunique()==1 else None;block.append({'pattern_id':b['pattern_id'],'pattern_type':typ,'tx_count':len(z),'exact_unique':exact,'fully_in_target':fully,'overlap_target':overlap,'cycle_simple_closed':cycle,'fanin_center':center})
 b=pd.DataFrame(block);b.to_parquet(out/'PATTERN_BLOCKS.parquet',index=False)
 eligible_f=b[b.pattern_type.eq('FAN-IN')&b.exact_unique&b.fully_in_target&b.fanin_center.notna()];partial_f=b[b.pattern_type.eq('FAN-IN')&b.overlap_target&~b.pattern_id.isin(eligible_f.pattern_id)];fpos=set(eligible_f.fanin_center);funk=set(partial_f.fanin_center.dropna())-fpos
 eligible_c=b[b.pattern_type.eq('CYCLE')&b.exact_unique&b.fully_in_target&b.cycle_simple_closed];partial_c=b[b.pattern_type.eq('CYCLE')&b.overlap_target&~b.pattern_id.isin(eligible_c.pattern_id)];zz=m[m.pattern_id.isin(eligible_c.pattern_id)];cp=set(zz.source)|set(zz.target);zz=m[m.pattern_id.isin(partial_c.pattern_id)];cu=(set(zz.source)|set(zz.target))-cp
 # No invalid/ambiguous overlapping listed block is allowed to silently make participants negative.
 bad=b[b.overlap_target&b.pattern_type.isin(['FAN-IN','CYCLE'])&~b.exact_unique];assert len(bad)==0,'unresolved overlapping pattern blocks require explicit classification'
 db=duckdb.connect();db.execute('SET threads=2');db.execute("SET memory_limit='3GB'");db.register('cohort',cohort[['account_id']]);g=db.execute('''WITH p AS (SELECT e.source,e.target FROM read_parquet(?) e JOIN read_parquet(?) y USING(txid) WHERE e.minute>=? AND e.minute<? AND y.is_laundering=1), endpoint AS (SELECT source account_id FROM p UNION SELECT target account_id FROM p) SELECT c.account_id,CAST(e.account_id IS NOT NULL AS INTEGER) AS "label" FROM cohort c LEFT JOIN endpoint e USING(account_id) ORDER BY c.account_id''',[str(G),str(Y),START,END]).df();assert len(g)==len(cohort) and g.account_id.is_unique;g['fanin_center']=pd.array([1 if a in fpos else pd.NA if a in funk else 0 for a in g.account_id],dtype='Int64');g['cycle_pattern']=pd.array([1 if a in cp else pd.NA if a in cu else 0 for a in g.account_id],dtype='Int64');g.to_parquet(out/'ACCOUNT_LABELS_EVALUATOR_ONLY.parquet',index=False)
 z=cohort.merge(g,on='account_id',validate='one_to_one');summary={'pattern_blocks':dict(Counter(b.pattern_type)),'pattern_match_status':dict(Counter(m.status)),'fanin_full_blocks':len(eligible_f),'fanin_partial_blocks':len(partial_f),'cycle_full_blocks':len(eligible_c),'cycle_partial_blocks':len(partial_c),'active_accounts':len(z),'overall_positive':int(z.label.sum()),'fanin_candidate_accounts':int(z.fanin.sum()),'fanin_candidate_pattern_positive':int(z.loc[z.fanin,'fanin_center'].sum()),'fanin_candidate_pattern_unknown':int(z.loc[z.fanin,'fanin_center'].isna().sum()),'cycle3_candidate_accounts':int(z.cycle3.sum()),'cycle3_candidate_pattern_positive':int(z.loc[z.cycle3,'cycle_pattern'].sum()),'cycle3_candidate_pattern_unknown':int(z.loc[z.cycle3,'cycle_pattern'].isna().sum()),'pattern_nonparticipation_is_not_clean':True,'labels_used_for_candidates_or_features':False};save(out/'SUMMARY.json',summary);save(out/'SHA256.json',{p.name:sha(p) for p in out.iterdir() if p.is_file()});print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':
 if sys.argv[1:]==['cohort']:cohort()
 elif sys.argv[1:]==['truth']:truth()
 else:raise SystemExit('cohort | truth')
