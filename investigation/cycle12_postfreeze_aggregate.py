#!/usr/bin/env python3
"""Link reviewed Cycle responses only after the immutable prelink freeze."""
import collections,hashlib,json,os
from pathlib import Path
R=Path(__file__).resolve().parents[1];L=R/'outputs/amlworld_cycle12_four_strata_live_v1';D=L/'review';S=R/'outputs/amlworld_cycle12_four_strata_investigation_v1';O=R/'outputs/amlworld_cycle12_four_strata_aggregate_v1'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
 fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
 with os.fdopen(fd,'w') as f:json.dump(x,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
def text_of(raw):
 return ''.join(c.get('text','') for x in raw.get('output',[]) for c in x.get('content',[]) if c.get('type')=='output_text')
def usable(row,field):
 if not row or not row['review']:return False
 for issue in (row.get('citation_lint') or {}).get('issues',[]):
  loc=issue.get('location',''); named=issue.get('field','')
  if issue.get('kind')=='WRONG_REVIEW_ID':return False
  if field=='retention_opportunities' and issue.get('kind') in ('INAPPLICABLE_RETENTION_OPPORTUNITY','DUPLICATE_RETENTION_ID'):return False
  if field=='materiality' and (loc.startswith('/materiality') or loc.startswith('/material_issues') or issue.get('kind')=='MATERIAL_ERROR_WITHOUT_CITATION'):return False
  if loc.startswith('/'+field+'/') or named==field:return False
 return True
def main():
 pf=D/'PRELINK_FREEZE.json';pins=read(D/'PRELINK_SHA256.json');assert sha(pf)==pins['PRELINK_FREEZE.json']
 frozen=read(pf);assert frozen['condition_mapping_linked'] is False and frozen['labels_read'] is False and frozen['planned_responses']==56
 manifest=read(D/'PREPARE_MANIFEST.json');assert frozen['preparation_sha256']==sha(D/'PREPARE_MANIFEST.json') and manifest['custodian_mapping_sha256']==sha(D/'CUSTODIAN_MAPPING.json') and manifest['review_index_sha256']==sha(D/'REVIEW_INDEX.json')
 records={x['review_id']:x for x in frozen['records']};mapping=read(D/'CUSTODIAN_MAPPING.json');assert len(records)==len(mapping['mapping'])
 roster={x['case_id']:x for x in read(S/'ROSTER_CUSTODIAN.json')};assert len(roster)==28
 rows=[]
 for link in mapping['mapping']:
  rid=link['review_id'];item=records[rid];raw=D/'raw'/f'{rid}.json';receipt=D/'receipts'/f'{rid}.json';assert sha(raw)==item['raw_sha256'] and sha(receipt)==item['receipt_sha256']
  rec=read(receipt);result=None
  if rec['state']=='COMPLETE':
   result=json.loads(text_of(read(raw)))
  rows.append({'case_id':link['case_id'],'arm':link['arm'],'selection_group':roster[link['case_id']]['selection_group'],'strong_group':roster[link['case_id']]['strong_group'],'review_id':rid,'review_state':rec['state'],'citation_lint':rec.get('lint'),'review':result})
 # Keep raw automated labels and independently record citation-lint concerns.
 # A checked quote alone is not an expert-verified finding.
 fields=['materiality','unsupported_suspicion','unjustified_exclusion','counter_evidence','investigation_action']
 summary={'planned_accounts':28,'planned_reports':56,'reviewed_reports':len(rows),'skipped_generation':mapping['skipped_generation'],'reviewer_type':'AUTOMATED_LLM','labels_accessed':False,'quality_caveat':'Model ratings remain automated; exact quotes/IDs and in-scope TX do not independently establish semantic correctness.','arms':{},'paired':{},'groups':{},'strong_group_count':len(set(x['strong_group'] for x in roster.values()))}
 for arm in ('B','C'):
  rr=[x for x in rows if x['arm']==arm];summary['arms'][arm]={}
  for field in fields:
   vals=[x['review'][field]['status'] if usable(x,field) else 'NOT_ASSESSABLE_OR_INVALID_CITATION' for x in rr];summary['arms'][arm][field]=dict(collections.Counter(vals))
  retention=collections.Counter()
  for case in roster:
   key=read(R/'outputs/amlworld_cycle12_four_strata_preexecution_v2/case_keys'/f'{case}.json');expected=[q['id'] for q in key['retention_opportunities'] if q['applicable']]
   row=next((r for r in rr if r['case_id']==case),None)
   vals={v['claim_id']:v['status'] for v in row['review']['retention_opportunities']} if usable(row,'retention_opportunities') else {}
   for claim in expected:retention[vals.get(claim,'NOT_ASSESSABLE_OR_MISSING')]+=1
  summary['arms'][arm]['retention_opportunities']=dict(retention)
  summary['arms'][arm]['q5_interpretations']=dict(collections.Counter(row['review']['q5']['response_interpretation'] for row in rr if usable(row,'q5')))
  summary['arms'][arm]['planned']=28;summary['arms'][arm]['review_complete']=sum(bool(row['review']) for row in rr)
  summary['arms'][arm]['citation_lint_issues']=sum(bool((row.get('citation_lint') or {}).get('issues')) for row in rr)
 case_rows=collections.defaultdict(dict)
 for row in rows:case_rows[row['case_id']][row['arm']]=row
 for field,positive,negative in [('materiality',{'M1','M2'},{'M0'}),('unsupported_suspicion',{'YES'},{'NO'}),('unjustified_exclusion',{'YES'},{'NO'}),('counter_evidence',{'PASS'},{'FAIL','PARTIAL'}),('investigation_action',{'PASS'},{'FAIL','PARTIAL'})]:
  counts=collections.Counter()
  for case in roster:
   pair=case_rows.get(case,{});b=pair.get('B');c=pair.get('C')
   if not b or not c or not b['review'] or not c['review']:counts['incomplete_pair']+=1;continue
   if not usable(b,field) or not usable(c,field):counts['not_assessable_pair']+=1;continue
   bs=b['review'][field]['status'];cs=c['review'][field]['status']
   if bs not in positive|negative or cs not in positive|negative:counts['not_assessable_pair']+=1
   elif bs in positive and cs in positive:counts['both_positive']+=1
   elif bs in positive:counts['B_only_positive']+=1
   elif cs in positive:counts['C_only_positive']+=1
   else:counts['neither_positive']+=1
  summary['paired'][field]={'positive_statuses':sorted(positive),'negative_statuses':sorted(negative),'counts':dict(counts)}
 for case,ro in roster.items():
  group=ro['selection_group'];summary['groups'].setdefault(group,{'planned':0,'complete_review_pairs':0,'strong_groups':[],'materiality_B':{},'materiality_C':{}});entry=summary['groups'][group];entry['planned']+=1
  if case in case_rows and all(a in case_rows[case] and case_rows[case][a]['review'] for a in ('B','C')):entry['complete_review_pairs']+=1
  for arm in ('B','C'):
   row=case_rows.get(case,{}).get(arm);val=row['review']['materiality']['status'] if usable(row,'materiality') else 'NOT_ASSESSABLE_OR_INVALID_CITATION';count=entry['materiality_'+arm];count[val]=count.get(val,0)+1
  entry['strong_groups'].append(ro['strong_group'])
 for x in summary['groups'].values():x['unique_strong_groups']=len(set(x.pop('strong_groups')))
 O.mkdir(exist_ok=False,mode=0o700);save(O/'PAIRED_REVIEWS.json',rows);save(O/'SUMMARY.json',summary);save(O/'SHA256.json',{'PAIRED_REVIEWS.json':sha(O/'PAIRED_REVIEWS.json'),'SUMMARY.json':sha(O/'SUMMARY.json'),'prelink_sha256':sha(pf),'aggregator_sha256':sha(Path(__file__))});print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
