"""Strict pointer, source and typed-Q5 validation; no model calls."""
import re
from pathlib import Path
import jsonschema
R=Path(__file__).resolve().parents[1];CON=R/'outputs/amlworld_rich_integrated_review_contract_v3'
def pointer(root,path):
 if path=='':return root
 if not path.startswith('/'):raise ValueError('invalid pointer')
 out=root
 for part in path[1:].split('/'):
  if re.search(r'~(?![01])',part):raise ValueError('bad escape')
  key=part.replace('~1','/').replace('~0','~')
  if isinstance(out,list):
   if not re.fullmatch(r'0|[1-9][0-9]*',key):raise ValueError('bad index')
   out=out[int(key)]
  elif isinstance(out,dict):out=out[key]
  else:raise ValueError('pointer into scalar')
 return out
def match_quote(text,quote,path):
 if not isinstance(text,str) or not quote:return None
 candidates=[('EXACT',quote)]
 if len(quote)>1 and quote[0]==quote[-1] and quote[0] in ('"',"'",'“','”'):
  candidates.append(('SURROUNDING_QUOTES',quote[1:-1]))
 if quote.startswith('“') and quote.endswith('”'):candidates.append(('SURROUNDING_QUOTES',quote[1:-1]))
 parts=path.split('/');key=parts[-1].replace('~1','/').replace('~0','~')
 if re.fullmatch(r'0|[1-9][0-9]*',key) and len(parts)>2:key=parts[-2].replace('~1','/').replace('~0','~')
 prefix='"'+key+'":"'
 if quote.startswith(prefix):
  inner=quote[len(prefix):];candidates.append(('JSON_KEY_WRAPPER',inner[:-1] if inner.endswith('"') else inner))
 for mode,s in candidates:
  if s and s in text:return {'mode':mode,'matched_text':s,'start':text.index(s),'end':text.index(s)+len(s)}
 return None
def validate(output,packet,schema):
 jsonschema.Draft202012Validator(schema).validate(output)
 if output['review_id']!=packet['review_id']:raise ValueError('review_id mismatch')
 answer=packet['single_response'];oracle=packet['ledger_only_oracle'];valid=set(oracle['evidence_domain_txids']);scope=oracle['scope_id'];flags=[];resolved=[]
 def check(c,loc):
  errors=[]
  try:m=match_quote(pointer(answer,c['response_pointer']),c['quote'],c['response_pointer'])
  except (KeyError,IndexError,ValueError,TypeError):m=None
  if not m:errors.append('QUOTE_OR_POINTER_UNVERIFIABLE')
  if not set(c['ledger_txids'])<=valid:errors.append('TX_OUTSIDE_SOURCE_DOMAIN')
  if not set(c['scope_ids'])<={scope}:errors.append('SCOPE_INVALID')
  if not c['ledger_txids'] and not c['scope_ids']:errors.append('SOURCE_MISSING')
  if errors:flags.append({'field':loc,'reasons':errors})
  resolved.append({'field':loc,'pointer':c['response_pointer'],'raw_quote':c['quote'],'resolution':m,'txids':c['ledger_txids'],'scope_ids':c['scope_ids'],'errors':errors})
  return not errors
 statuses={}
 requirements={'materiality':{'M1','M2'},'unsupported_suspicion':{'YES'},'unjustified_exclusion':{'YES'},'counter_evidence':{'PASS','PARTIAL','FAIL'},'investigation_action':{'PASS','PARTIAL','FAIL'}}
 for field,require in requirements.items():
  v=output[field];cs=v['citations'];checks=[check(c,field) for c in cs]
  if v['status'] in require and not cs:flags.append({'field':field,'reasons':['REQUIRED_CITATION_MISSING']})
  bad=(cs and not all(checks)) or (v['status'] in require and not cs)
  statuses[field]='NOT_ASSESSABLE' if bad else v['status']
 opportunities=[];seen=set();supported={q for q in ('Q1','Q2','Q3','Q5','Q6') if oracle['verdicts'][q]=='SUPPORTED'}
 for v in output['retention_opportunities']:
  q=v['claim_id'];assert q not in seen,'duplicate opportunity';seen.add(q);checks=[check(c,'retention_'+q) for c in v['citations']];bad=(q not in supported and v['status'] in ('RETAINED','OMITTED')) or (v['status']=='RETAINED' and not checks) or (checks and not all(checks))
  if bad:flags.append({'field':'retention_'+q,'reasons':['OPPORTUNITY_OR_CITATION_UNVERIFIABLE']})
  opportunities.append({'claim_id':q,'status':'NOT_ASSESSABLE' if bad else v['status'],'original_status':v['status'],'relevance_reason':v['relevance_reason']})
 for q in sorted(supported-seen):opportunities.append({'claim_id':q,'status':'NOT_ASSESSABLE','original_status':'MISSING','relevance_reason':'not supplied'});flags.append({'field':'retention_'+q,'reasons':['OPPORTUNITY_MISSING']})
 q5=output['q5'];qchecks=[check(c,'q5') for c in q5['citations']];qstate=q5['ledger_state'];qbad=qstate!=oracle['verdicts']['Q5'] or (qchecks and not all(qchecks))
 if q5['response_interpretation']=='CERTIFIED_REPEAT':
  alltx={t for c in q5['citations'] for t in c['ledger_txids']};w=oracle['objective_evidence']['Q5_repeat_witnesses'];qbad=qbad or not any({z['anchor_a'],z['anchor_b']}<=alltx for z in w)
 if q5['response_interpretation']=='COMPLETE_NEGATIVE' and oracle['verdicts']['Q5']!='CONTRADICTED':qbad=True
 if qbad:flags.append({'field':'q5','reasons':['Q5_STATE_OR_WITNESS_UNVERIFIABLE']})
 issues=[]
 for n,issue in enumerate(output['material_issues']):
  checks=[check(c,'issue_'+str(n)) for c in issue['citations']];issues.append({'issue_index':n,'verified_citations':bool(checks) and all(checks),'effect':issue['investigation_effect']})
 return {'statuses':statuses,'retention_opportunities':opportunities,'q5_validation':'NOT_ASSESSABLE' if qbad else 'STRUCTURALLY_VALID','material_issues':issues,'resolved_citations':resolved,'flags':flags,'note':'source ID in domain and quote position do not independently establish full semantic correctness'}
