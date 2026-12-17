#!/usr/bin/env python3
"""Create 56 Responses wire requests offline; no credentials or network."""
import hashlib,json
from pathlib import Path
import jsonschema,tiktoken
R=Path(__file__).resolve().parents[1];S=R/'outputs/amlworld_cycle12_four_strata_investigation_v1';K=R/'outputs/amlworld_cycle12_four_strata_preexecution_v2';E=R/'outputs/amlworld_cycle12_four_strata_review_contract_v1';O=R/'outputs/amlworld_cycle12_four_strata_wire_preflight_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
assert not O.exists() and read(K/'VALIDATION.json')['status']=='PASS_LEDGER_KEYS_AND_COST_ARITHMETIC'
for root in [S,K,E]:
 for name,h in read(root/'SHA256.json').items():assert sha(root/name)==h,(root,name)
schema=read(S/'OUTPUT_JSON_SCHEMA.json');jsonschema.Draft202012Validator.check_schema(schema)
policy={'status':'WIRE_ADAPTER_POLICY_FROZEN_BEFORE_CONSTRUCTION','source_manifest_sha256':sha(S/'SHA256.json'),'key_manifest_sha256':sha(K/'SHA256.json'),'review_contract_sha256':sha(E/'SHA256.json'),'builder_sha256':sha(Path(__file__)),'model':'gpt-5.2-2025-12-11','reasoning_effort':'medium','max_output_tokens':8192,'service_tier':'default','store':False,'truncation':'disabled','schema':'strict JSON Schema from frozen Cycle schema','input':'frozen original input object exactly JSON encoded; no other arm, label, scores or evaluation key','pilot_order':read(K/'PILOT_ORDER.json'),'budget':'UNSET; no paid request may be sent','scope':'offline wire construction only; project access was verified separately by free metadata GET','no_api':True}
O.mkdir(mode=0o700);dump(O/'WIRE_POLICY.json',policy);dump(O/'WIRE_POLICY_SHA256.json',{'WIRE_POLICY.json':sha(O/'WIRE_POLICY.json')});(O/'requests').mkdir();enc=tiktoken.get_encoding('o200k_base');rows=[]
for case in read(S/'ROSTER_CUSTODIAN.json'):
 for arm in ['B','C']:
  case_id=case['case_id'];src=S/'requests'/f'{case_id}_{arm}.json';old=read(src)
  assert old['model_planning_default']=='gpt-5.2-2025-12-11'
  wire={'model':old['model_planning_default'],'reasoning':{'effort':'medium'},'max_output_tokens':8192,'service_tier':'default','store':False,'truncation':'disabled','instructions':old['instructions'],'input':json.dumps(old['input'],ensure_ascii=False,sort_keys=True,separators=(',',':')),'text':{'format':{'type':'json_schema','name':'cycle_investigation_report','strict':True,'schema':schema}}}
  assert json.loads(wire['input'])==old['input'] and wire['instructions']==old['instructions'] and wire['text']['format']['schema']==schema
  dst=O/'requests'/f'{case_id}_{arm}.json';dump(dst,wire);n=len(enc.encode(json.dumps(wire,ensure_ascii=False,sort_keys=True,separators=(',',':'))));assert n+8192+512<100000 and n+8192<400000
  rows.append({'case_id':case_id,'arm':arm,'source_sha256':sha(src),'wire_sha256':sha(dst),'estimated_wire_tokens':n,'reserved_generation_usd':round(((n+512)*1.75+8192*14)/1e6,8),'pilot':case_id in policy['pilot_order']['cases']})
assert len(rows)==56 and sum(x['pilot'] for x in rows)==4
for case in read(S/'ROSTER_CUSTODIAN.json'):
 k=case['case_id'];b=read(O/'requests'/f'{k}_B.json');c=read(O/'requests'/f'{k}_C.json');bi=json.loads(b['input']);ci=json.loads(c['input']);assert bi['common']==ci['common'];assert set(bi)=={'common'} and set(ci)=={'common','verified_process_evidence'}
 for field in ['model','reasoning','max_output_tokens','service_tier','store','truncation','instructions','text']:assert b[field]==c[field]
dump(O/'WIRE_INDEX_CUSTODIAN.json',rows);s={'status':'OFFLINE_WIRE_PREPARED_NO_LIVE_CONTROLLER','requests':len(rows),'pilot_requests':4,'schema_valid':True,'model':'gpt-5.2-2025-12-11','reasoning':'medium','max_output_tokens':8192,'truncation_disabled':True,'all_common_inputs_equal':True,'max_wire_tokens':max(x['estimated_wire_tokens'] for x in rows),'max_reserve_per_generation_usd':max(x['reserved_generation_usd'] for x in rows),'sum_generation_worstcase_reserves_usd':round(sum(x['reserved_generation_usd'] for x in rows),6),'preflight_cost_note':'local token counts and public prices, not actual provider billing or strict account balance','live_guarded_controller':'NOT_IMPLEMENTED_OR_TESTED_FOR_THIS_RUN','project_access':'free GET checked separately, not part of this build','budget':'UNSET','api_calls':0,'generated_responses':0,'labels_read':False}
dump(O/'SUMMARY.json',s);dump(O/'SHA256.json',{str(p.relative_to(O)):sha(p) for p in sorted(O.rglob('*')) if p.is_file() and p.name!='SHA256.json'});print(json.dumps(s,indent=2))
