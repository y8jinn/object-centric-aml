#!/usr/bin/env python3
"""Link only after individual-review freeze; no label or network access."""
import collections, hashlib, importlib.util, json
from pathlib import Path
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent;D=O/'review'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,x):
 with p.open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
def output(x):return ''.join(c.get('text','') for o in x.get('output',[]) for c in o.get('content',[]) if c.get('type')=='output_text')
spec=importlib.util.spec_from_file_location('cycle_aggregate',R/'src/cycle12_postfreeze_aggregate.py');cycle=importlib.util.module_from_spec(spec);spec.loader.exec_module(cycle)
freeze=read(D/'PRELINK_FREEZE.json');assert sha(D/'PRELINK_FREEZE.json')==read(D/'PRELINK_SHA256.json')['PRELINK_FREEZE.json'];assert not freeze['mapping_opened_for_comparison'] and not freeze['labels_read']
meta=read(D/'PREPARE_MANIFEST.json');assert meta['mapping_sha256']==sha(D/'CUSTODIAN_MAPPING.json')
frozen={x['review_id']:x for x in freeze['review_records']};mapping=read(D/'CUSTODIAN_MAPPING.json');assert set(frozen)=={x['review_id'] for x in mapping}
oldfan=read(R/'outputs/amlworld_rich_integrated_review_paired_v5/LINKED_REVIEWS.json');oldcycle=read(R/'outputs/amlworld_cycle12_four_strata_aggregate_v1/PAIRED_REVIEWS.json')
fields=['materiality','unsupported_suspicion','unjustified_exclusion','counter_evidence','investigation_action']
rows=[]
for m in mapping:
 rid=m['review_id'];raw=D/'raw'/f'{rid}.json';rec=D/'receipts'/f'{rid}.json';assert sha(raw)==frozen[rid]['raw_sha256'] and sha(rec)==frozen[rid]['receipt_sha256'];receipt=read(rec)
 statuses={x:'NOT_ASSESSABLE' for x in fields};ret=[]
 if receipt['state']=='COMPLETE':
  rr=json.loads(output(read(raw)))
  if m['type']=='fanin':statuses=receipt['validation']['statuses'];ret=receipt['validation']['retention_opportunities']
  else:
   z={'review':rr,'citation_lint':receipt['validation']}
   statuses={x:rr[x]['status'] if cycle.usable(z,x) else 'NOT_ASSESSABLE' for x in fields}
   if cycle.usable(z,'retention_opportunities'):ret=rr['retention_opportunities']
 rows.append({'type':m['type'],'case':m['case_id'],'arm':'A','statuses':statuses,'retention':ret,'review_id':rid,'review_state':receipt['state']})
for x in oldfan:rows.append({'type':'fanin','case':x['case'],'arm':x['arm'],'statuses':x['statuses'],'retention':x['retention'],'review_id':x['review_id'],'review_state':x['review_status']})
for x in oldcycle:
 statuses={k:x['review'][k]['status'] if cycle.usable(x,k) else 'NOT_ASSESSABLE' for k in fields}
 ret=x['review']['retention_opportunities'] if cycle.usable(x,'retention_opportunities') else []
 rows.append({'type':'cycle','case':x['case_id'],'arm':x['arm'],'statuses':statuses,'retention':ret,'review_id':x['review_id'],'review_state':x['review_state']})
idx={(x['type'],x['case'],x['arm']):x for x in rows};assert len(idx)==len(rows)
manifest=read(O/'REQUEST_MANIFEST.json');cases={typ:sorted(x['case_id'] for x in manifest if x['type']==typ) for typ in ('fanin','cycle')};assert len(cases['fanin'])==48 and len(cases['cycle'])==28
fanmap={x['case']:x['review_id'] for x in read(R/'outputs/amlworld_rich_integrated_review_custodian_v4/REVIEW_KEY.json') if x['arm']=='B'}
eligible={}
for typ in cases:
 for case in cases[typ]:
  if typ=='fanin':
   wire=read(R/'outputs/amlworld_rich_integrated_review_packets_v4/requests'/(fanmap[case]+'.json'))
   verdicts=json.loads(wire['input'])['ledger_only_oracle']['verdicts'];eligible[typ,case]={q for q in ('Q1','Q2','Q3','Q5','Q6') if verdicts[q]=='SUPPORTED'}
  else:
   key=read(R/'outputs/amlworld_cycle12_four_strata_preexecution_v2/case_keys'/f'{case}.json');eligible[typ,case]={x['id'] for x in key['retention_opportunities'] if x['applicable']}
definitions={'materiality':({'M1','M2'},{'M0'}),'unsupported_suspicion':({'YES'},{'NO'}),'unjustified_exclusion':({'YES'},{'NO'}),'counter_evidence':({'PASS'},{'PARTIAL','FAIL'}),'investigation_action':({'PASS'},{'PARTIAL','FAIL'})}
summary={'planned_cases':{'fanin':48,'cycle':28},'reviewer':'AUTOMATED_LLM GPT-6.1 Sol high','no_labels_read':True,'groups':{},'paired':{},'retention':{},'notes':['A and previous B/C reviews made at different times; arm may be inferred from answer.','A-to-B includes context plus previously calculated information and, for Fan-in, score/rank.','Reviewer source TX and quotations checked mechanically; semantic correctness remains automated, not human expert review.','Missing reviews and inapplicable items excluded, never treated as error-free.']}
for typ in cases:
 summary['groups'][typ]={};summary['paired'][typ]={};summary['retention'][typ]={}
 for arm in ('A','B','C'):
  subset=[idx.get((typ,c,arm)) for c in cases[typ]];g={}
  for field in fields:
   counts=collections.Counter(z['statuses'].get(field,'NOT_ASSESSABLE') if z else 'NOT_ASSESSABLE' for z in subset)
   valid=definitions[field][0]|definitions[field][1];g[field]={'counts':dict(counts),'planned':len(subset),'assessable':sum(counts[k] for k in valid)}
  summary['groups'][typ][arm]=g
  counts=collections.Counter()
  for case,row in zip(cases[typ],subset):
   actual={x['claim_id']:x['status'] for x in row['retention']} if row else {}
   for k in eligible[typ,case]:counts[actual.get(k,'NOT_ASSESSABLE')]+=1
  summary['retention'][typ][arm]={'counts':dict(counts),'assessable':counts['RETAINED']+counts['OMITTED'],'note':'Cycle: fixed case-family opportunities; Fan-in: oracle-supported opportunities with per-response relevance.'}
 for a,b in [('A','B'),('B','C'),('A','C')]:
  result={}
  for field,(pos,neg) in definitions.items():
   counts=collections.Counter()
   for case in cases[typ]:
    x=idx.get((typ,case,a));y=idx.get((typ,case,b));av=x['statuses'][field] if x else 'NOT_ASSESSABLE';bv=y['statuses'][field] if y else 'NOT_ASSESSABLE'
    if av not in pos|neg or bv not in pos|neg:counts['NOT_ASSESSABLE']+=1
    else:counts[('FIRST_POSITIVE' if av in pos else 'FIRST_NEGATIVE')+'__'+('SECOND_POSITIVE' if bv in pos else 'SECOND_NEGATIVE')]+=1
   result[field]={'counts':dict(counts),'planned_pairs':len(cases[typ]),'positive':'error for first three metrics, PASS for last two'}
  oppcounts=collections.Counter()
  for case in cases[typ]:
   x=idx.get((typ,case,a));y=idx.get((typ,case,b))
   if not x or not y:continue
   xr={z['claim_id']:z['status'] for z in x['retention']};yr={z['claim_id']:z['status'] for z in y['retention']}
   for k in eligible[typ,case]:
    xv=xr.get(k,'NOT_ASSESSABLE');yv=yr.get(k,'NOT_ASSESSABLE')
    if xv in ('RETAINED','OMITTED') and yv in ('RETAINED','OMITTED'):oppcounts[xv+'__'+yv]+=1
    else:oppcounts['NOT_COMPARABLE']+=1
  result['retention_paired_opportunities']=dict(oppcounts);summary['paired'][typ][a+'_to_'+b]=result
put(O/'RETENTION_ELIGIBILITY.json',[{'type':typ,'case':case,'eligible_claim_ids':sorted(eligible[typ,case])} for typ in cases for case in cases[typ]])
put(O/'THREE_ARM_LINKED_REVIEWS_V2.json',rows);put(O/'THREE_ARM_SUMMARY_V2.json',summary)
print(json.dumps(summary,ensure_ascii=False,indent=2))
