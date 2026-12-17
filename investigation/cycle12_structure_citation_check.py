#!/usr/bin/env python3
"""Offline mechanical check; never treat passing citations as semantic correctness."""
import json
from pathlib import Path
import jsonschema
R=Path(__file__).resolve().parents[1];O=R/'outputs/amlworld_cycle12_evidence_investigation_ready_offline_v3'
SCHEMA=json.loads((O/'OUTPUT_JSON_SCHEMA.json').read_text())
def check(common,response):
 errors=[]
 try:jsonschema.validate(response,SCHEMA)
 except jsonschema.ValidationError as e:return {'structure':'FAIL','mechanical_citations':'NOT_ASSESSABLE','semantic_review':'PENDING_REVIEW','errors':[e.message]}
 ledger={x['txid']:x for x in common['ledger_physical_transactions']};accounts={x['account_id'] for x in common['documented_ownership']};scope=common['observation_scope']['scope_id']
 for i,obs in enumerate(response['observations']):
  if obs['scope_id']!=scope:errors.append({'observation':i,'kind':'INVALID_SCOPE_ID','value':obs['scope_id']})
  for t in obs['txids']:
   if t not in ledger:errors.append({'observation':i,'kind':'TX_OUT_OF_SCOPE','value':t})
  for a in obs['accounts']:
   if a not in accounts:errors.append({'observation':i,'kind':'ACCOUNT_OUT_OF_SCOPE','value':a})
 return {'structure':'PASS','mechanical_citations':'FAIL' if errors else 'PASS','semantic_review':'PENDING_REVIEW','errors':errors,'limitation':'Scope membership is not proof the cited TX supports the natural-language claim, role, causal linkage, counterevidence or decision; these need separate verification.'}
