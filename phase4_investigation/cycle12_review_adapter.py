#!/usr/bin/env python3
"""Prepare one blinded reviewer request and verify citations, no API calls."""
import json
from pathlib import Path
import jsonschema
R=Path(__file__).resolve().parents[1];E=R/'outputs/amlworld_cycle12_four_strata_review_contract_v1'
SCHEMA=json.loads((E/'REVIEW_SCHEMA.json').read_text());SYSTEM=(E/'SYSTEM_PROMPT.txt').read_text()
def make_wire(review_id,single_response,neutral_reference,precommitted_case_key):
 if not review_id or not isinstance(single_response,dict):raise ValueError('review id and parsed response required')
 data={'review_id':review_id,'single_response':single_response,'neutral_reference':neutral_reference,'case_key':precommitted_case_key}
 return {'model':'gpt-6.1-sol','reasoning':{'effort':'high'},'max_output_tokens':16384,'service_tier':'default','store':False,'truncation':'disabled','instructions':SYSTEM,'input':json.dumps(data,ensure_ascii=False,sort_keys=True,separators=(',',':')),'text':{'format':{'type':'json_schema','name':'cycle_individual_review','strict':True,'schema':SCHEMA}}}
def resolve(pointer,obj):
 if pointer=='':return obj
 if not isinstance(pointer,str) or not pointer.startswith('/'):raise ValueError('invalid JSON pointer')
 value=obj
 for key in pointer[1:].split('/'):
  key=key.replace('~1','/').replace('~0','~');value=value[int(key)] if isinstance(value,list) else value[key]
 return value
def lint_review(review_id,review,single_response,neutral_reference,case_key):
 """Return mechanical issues; do not auto-accept semantic correctness."""
 issues=[]
 try:jsonschema.validate(review,SCHEMA)
 except jsonschema.ValidationError as e:return {'schema':'FAIL','issues':[e.message],'semantic':'NOT_ASSESSABLE'}
 if review['review_id']!=review_id:issues.append({'kind':'WRONG_REVIEW_ID'})
 if review['materiality']['status'] in ('M1','M2') and not review['materiality']['citations'] and not any(x['citations'] for x in review['material_issues']):issues.append({'kind':'MATERIAL_ERROR_WITHOUT_CITATION'})
 for n in ['unsupported_suspicion','unjustified_exclusion']:
  if review[n]['status']=='YES' and not review[n]['citations']:issues.append({'kind':'AFFIRMATIVE_ERROR_WITHOUT_CITATION','field':n})
 ledger={x['txid'] for x in neutral_reference['common_source_facts']['ledger_physical_transactions']};scope=neutral_reference['common_source_facts']['observation_scope']['scope_id'];applicable={x['id'] for x in case_key['retention_opportunities'] if x['applicable']}
 for o in review['retention_opportunities']:
  if o['claim_id'] not in applicable and o['status'] not in ('NOT_MATERIAL','NOT_ASSESSABLE'):issues.append({'kind':'INAPPLICABLE_RETENTION_OPPORTUNITY','id':o['claim_id']})
 if len({x['claim_id'] for x in review['retention_opportunities']})!=len(review['retention_opportunities']):issues.append({'kind':'DUPLICATE_RETENTION_ID'})
 def walk(obj,where=''):
  if isinstance(obj,dict):
   if {'response_pointer','quote','ledger_txids','scope_ids'}<=set(obj):
    try:
     val=resolve(obj['response_pointer'],single_response)
     if not isinstance(val,str) or not obj['quote'] or obj['quote'] not in val:raise ValueError('quote mismatch')
    except (ValueError,IndexError,KeyError,TypeError):issues.append({'kind':'INVALID_RESPONSE_QUOTE','location':where})
    if any(x not in ledger for x in obj['ledger_txids']):issues.append({'kind':'TX_OUTSIDE_SCOPE','location':where})
    if any(x!=scope for x in obj['scope_ids']):issues.append({'kind':'INVALID_SCOPE','location':where})
   for k,v in obj.items():walk(v,where+'/'+k)
  elif isinstance(obj,list):
   for i,v in enumerate(obj):walk(v,where+'/'+str(i))
 walk(review)
 return {'schema':'PASS','issues':issues,'semantic':'PENDING_REVIEW','limitation':'valid quote and domain IDs do not prove the cited evidence supports the claim or that the reviewer is correct'}
