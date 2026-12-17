"""Only after 96 individual reviews frozen: link arms and compare adjudicators."""
import hashlib,json
from collections import Counter
from pathlib import Path
R=Path(__file__).resolve().parents[1];P=R/'outputs/amlworld_rich_integrated_review_prelink_v5';C=R/'outputs/amlworld_rich_integrated_review_custodian_v4';OLD=R/'outputs/amlworld_rich_semantic_reviews_paired_v2';S=R/'outputs/amlworld_rich_q5_citation_sensitivity_v1';O=R/'outputs/amlworld_rich_integrated_review_paired_v5'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def put(p,x):
 with p.open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
assert not O.exists();pre=read(P/'PRELINK_SHA256.json');assert pre['individual_attempts']==96 and not pre['arm_mapping_opened'] and sha(P/'INDIVIDUAL_BLIND_REVIEWS.json')==pre['blind_reviews_sha256']
rows=read(P/'INDIVIDUAL_BLIND_REVIEWS.json');assert len(rows)==96
# First access to case/arm mapping occurs after the prelink hash is verified.
for d in (C,OLD,S):
 for n,h in read(d/'SHA256.json').items():assert sha(d/n)==h,n
cust={x['review_id']:x for x in read(C/'REVIEW_KEY.json')};assert set(cust)=={x['review_id'] for x in rows}
old={(x['case'],x['arm']):x for x in read(OLD/'LINKED_REVIEWS.json')};old_s={(x['case'],x['arm']):x for x in read(S/'SENSITIVITY_ROWS.json')};names=('materiality','unsupported_suspicion','unjustified_exclusion','counter_evidence','investigation_action');linked=[]
for x in rows:
 m=cust[x['review_id']];v=x['result'];assert m['arm'] in ('B','C')
 states=v['validation']['statuses'] if v['status']=='COMPLETE' else {k:'NOT_ASSESSABLE' for k in names};assert set(states)==set(names)
 z=old[(m['case'],m['arm'])];o=old_s[(m['case'],m['arm'])]
 reviewer_sources=[]
 if v['status']=='COMPLETE':
  rr=v['original_review'];groups=[(name,rr.get(name,{})) for name in names]+[('q5',rr.get('q5',{}))]+[('retention_'+x['claim_id'],x) for x in rr.get('retention_opportunities',[])]+[('issue_'+str(j),x) for j,x in enumerate(rr.get('material_issues',[]))]
  for field,entry in groups:
   for citation in entry.get('citations',[]):reviewer_sources.append({'field':field,'response_pointer':citation['response_pointer'],'source_basis':citation['source_basis'],'original_precomputed_was_displayed':m['arm']=='C','note':'source basis labels factual reference, not demonstrated model reasoning; raw derivability requires separate proof'})
 linked.append({'review_id':x['review_id'],'case':m['case'],'arm':m['arm'],'review_status':v['status'],'statuses':states,'retention':v['validation']['retention_opportunities'] if v['status']=='COMPLETE' else [],'q5_validation':v['validation']['q5_validation'] if v['status']=='COMPLETE' else 'NOT_ASSESSABLE','original_precomputed_process_was_displayed':m['arm']=='C','raw_ledger_originally_shown_to_both':True,'raw_derivability_note':'precomputed presentation absent does not imply equivalent fact unavailable from raw data','reviewer_citation_sources':reviewer_sources,'ledger_factual_automatic':z['factual'],'q5_review':v['original_review']['q5'] if v['status']=='COMPLETE' else None,'old_gpt52_official_statuses':z['statuses'],'old_gpt52_citation_sensitivity_statuses':o['sensitivity_statuses']})
idx={(x['case'],x['arm']):x for x in linked};assert len(idx)==96
arms={}
for arm in ('B','C'):
 z=[x for x in linked if x['arm']==arm];assert len(z)==48;out={}
 for k in names:
  c=Counter(x['statuses'][k] for x in z);out[k]={'counts':dict(c),'planned':48,'assessable':48-c['NOT_ASSESSABLE']-c['NOT_APPLICABLE']}
 opp=[y for x in z for y in x['retention'] if x['ledger_factual_automatic'].get('verdicts',{}).get(y['claim_id'],{}).get('expected')=='SUPPORTED'];nonop=sum(1 for x in z for y in x['retention'] if x['ledger_factual_automatic'].get('verdicts',{}).get(y['claim_id'],{}).get('expected')!='SUPPORTED');c=Counter(y['status'] for y in opp);out['retention']={'counts':dict(c),'assessable_opportunities':c['RETAINED']+c['OMITTED'],'excluded_non_positive_oracle_entries':nonop,'note':'only frozen oracle SUPPORTED opportunities; reviewer-evaluated relevance may differ between arms; negatives separately assessed under counter-evidence'};out['q5_validation']=dict(Counter(x['q5_validation'] for x in z));out['ledger_factual_automatic']={'schema_valid':sum(x['ledger_factual_automatic'].get('schema_valid',False) for x in z),'valid_tx_references':sum(x['ledger_factual_automatic'].get('valid_tx_references',0) for x in z),'all_tx_references':sum(x['ledger_factual_automatic'].get('cited_tx_references',0) for x in z),'q5_citation_pattern_ok':sum(x['ledger_factual_automatic'].get('verdicts',{}).get('Q5',{}).get('objective_citation_pattern_ok',False) for x in z),'note':'ID membership alone does not prove citation relevance; Q4 verdict mismatch does not itself mean a factual error'};arms[arm]=out
paired={}
for metric,yes,no in [('materiality',{'M1','M2'},{'M0'}),('unsupported_suspicion',{'YES'},{'NO'}),('unjustified_exclusion',{'YES'},{'NO'}),('counter_evidence',{'PASS'},{'PARTIAL','FAIL'}),('investigation_action',{'PASS'},{'PARTIAL','FAIL'})]:
 c=Counter()
 for case in sorted({x['case'] for x in linked}):
  b=idx[case,'B']['statuses'][metric];a=idx[case,'C']['statuses'][metric]
  if b not in yes|no or a not in yes|no:c['NOT_ASSESSABLE']+=1
  else:c[('B_YES_' if b in yes else 'B_NO_')+('C_YES' if a in yes else 'C_NO')]+=1
 paired[metric]={'counts':dict(c),'planned_pairs':48,'positive_event':'M1/M2 or YES for errors; PASS for counter/action'}
agreement={}
for metric in names:
 valid={'M0','M1','M2'} if metric=='materiality' else ({'YES','NO'} if metric in ('unsupported_suspicion','unjustified_exclusion') else {'PASS','PARTIAL','FAIL'})
 for basis in ('official','citation_sensitivity'):
  key='old_gpt52_'+('official_statuses' if basis=='official' else 'citation_sensitivity_statuses');c=Counter()
  for x in linked:
   old=x[key].get(metric,'NOT_ASSESSABLE');new=x['statuses'][metric]
   if old not in valid or new not in valid:c['NOT_COMPARABLE']+=1
   elif old==new:c['AGREE']+=1
   else:c['DISAGREE']+=1
  agreement[metric+'_'+basis]=dict(c)
O.mkdir(mode=0o700);put(O/'LINKED_REVIEWS.json',linked);put(O/'SUMMARY.json',{'planned_cases':48,'planned_responses':96,'review_complete':pre['complete'],'review_failed':pre['failed'],'arms':arms,'paired':paired,'gpt52_vs_gpt61':agreement,'prelink_sha256':pre['blind_reviews_sha256'],'reviewer':'AUTOMATED_LLM_API gpt-6.1-sol high; not human','source_visibility':'attribute original precomputed presentation only after individual freeze; answer text can reveal representation','no_aml_labels_read':True,'not_independent_generalization':True});put(O/'SHA256.json',{x.name:sha(x) for x in O.iterdir() if x.is_file()});print(json.dumps(read(O/'SUMMARY.json'),indent=2))
