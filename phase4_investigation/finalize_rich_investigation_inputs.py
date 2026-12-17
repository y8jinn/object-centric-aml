"""Freeze packet v2 with original E1–E3 per-scope completeness, no labels/API."""
import hashlib,json
from pathlib import Path
import pandas as pd,tiktoken
R=Path(__file__).resolve().parents[1];V=R/'outputs/amlworld_rich_process_investigation_frozen_v3';O=R/'outputs/amlworld_rich_process_investigation_frozen_v4';E=R/'outputs/amlworld_e1_e3_development_pilot_v1';X=R/'outputs/amlworld_rich_process_investigation_exposure_audit_v2';A=R/'outputs/amlworld_rich_process_investigation_independent_audit_v2'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n')
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def dig(x):return hashlib.sha256(canon(x).encode()).hexdigest()
assert not O.exists()
for p,h in read(V/'SHA256.json').items():assert sha(V/p)==h,p
for p,h in read(X/'OUTPUT_SHA256.json').items():assert sha(X/p)==h,p
assert not read(A/'AUDIT.json')['Q1_reconstructed_selected_transitions_errors']
coverage=pd.read_parquet(E/'PROCESS_EVIDENCE.parquet',columns=['account_id','owner_complete','prior_complete','post_complete']).set_index('account_id');assert coverage.index.is_unique
enc=tiktoken.get_encoding('o200k_base');O.mkdir();oracle=read(V/'evaluator_only/ORACLE.json');requests=[];fair=[]
for p in sorted((V/'requests').glob('*/B.json')):
 cid=p.parent.name;b=read(p);c=read(p.parent/'C.json');bi=json.loads(b['input']);ci=json.loads(c['input']);assert bi['common']==ci['common'];co=bi['common'];row=coverage.loc[co['focal_account']]
 co['e1_e3']['coverage']={'documented_owner_complete':bool(row.owner_complete),'prior_12h_complete':bool(row.prior_complete),'post_2h_complete':bool(row.post_complete),'interpretation':'False or NULL witness means unknown under incomplete coverage; no transaction ID is fabricated for absence.'}
 ci['common']=co
 for arm,req,inp in [('B',b,bi),('C',c,ci)]:
  req['input']=canon(inp);dest=O/'requests'/cid/(arm+'.json');dump(dest,req);tok=len(enc.encode(canon(req)));requests.append({'case_id':cid,'arm':arm,'estimated_input_tokens':tok,'same_common_sha256':dig(co),'sha256':sha(dest),'under_local_limit':tok+8192+512<=100000})
 oracle[cid]['context_common_sha256']=dig(co);oracle[cid]['e1_e3_coverage']=co['e1_e3']['coverage'];fair.append({'case_id':cid,'same_common':True,'same_hash':dig(co)})
assert len(requests)==96 and len(fair)==48
for name in ('custodian_only/ROSTER.json','OUTPUT_SCHEMA.json'):
 dump(O/name,read(V/name))
rubric=read(V/'RUBRIC.json');rubric['top_bottom']='after response/rank/rule freeze, rank valid priority_score descending, runtime_id ascending for ties and select top 10; from remaining cases select bottom 10 by score ascending, runtime_id ascending; require at least 20 valid distinct cases or mark unavailable; separately phase3 top/bottom among same 48; no score combination; development labels only after separate user approval. Tied scores cannot support finer rank claims.';dump(O/'RUBRIC.json',rubric)
protocol=read(V/'EVALUATION_PROTOCOL.json');protocol['top_bottom']='after output, validation, and rule freeze: require >=20 valid per arm; top 10 by priority_score descending/runtime_id ascending; bottom 10 from remaining cases by priority_score ascending/runtime_id ascending; no score combination. Phase 3 comparator among same 48; later development-label join only with separate approval. Report tie sensitivity and incomplete conditions.';dump(O/'EVALUATION_PROTOCOL.json',protocol)
dump(O/'evaluator_only/ORACLE.json',oracle);dump(O/'REQUESTS.json',requests);dump(O/'FAIRNESS.json',fair);dump(O/'EXPOSURE_SUMMARY.json',read(X/'SUMMARY.json'))
fr=pd.DataFrame(requests);sums=fr.groupby('arm').estimated_input_tokens.sum().to_dict();maxes=fr.groupby('arm').estimated_input_tokens.max().to_dict();base=sum(sums.values())*1.75/1e6
budget={'model':'gpt-5.2-2025-12-11','reasoning':'medium','requests':96,'max_output_tokens_each':8192,'local_max_total_tokens_each':100000,'padding_tokens':512,'encoding':'o200k_base, entire serialized request + 512 guard; estimator not actual billed usage','input_tokens_sum':sums,'max_request_tokens':maxes,'over_limit':fr.loc[~fr.under_local_limit,['case_id','arm','estimated_input_tokens']].to_dict('records'),'uncached_input_usd_estimate':base,'output_1500_usd_total_estimate':base+96*1500*14/1e6,'output_3000_usd_total_estimate':base+96*3000*14/1e6,'output_8192_usd_total_estimate':base+96*8192*14/1e6,'price_per_million':{'input':1.75,'cached_input':0.175,'output_including_reasoning':14},'source':'https://developers.openai.com/api/docs/models/gpt-5.2','no_paid_calls':True,'semantic_review_cost_not_included':True,'strict_upper_charge_not_guaranteed':True}
dump(O/'TOKEN_COST_PREFLIGHT.json',budget)
status={'status':'FROZEN_OFFLINE_ONLY','case_count':48,'B_C_requests':96,'each_group':12,'common_ledger_and_context_match':True,'all_82_rich_C_features':True,'all_requests_fit_local_limit':not budget['over_limit'],'ledger_and_trace_independent_audit':str((A/'AUDIT.json').relative_to(R)),'e1_e3_coverage_added':'original owner/prior/post completeness from frozen process evidence; no feature or observation change','exposure_summary':str((X/'SUMMARY.json').relative_to(R)),'exposure_limitation':'Known 600-case diagnosis membership checked from label-free candidate/TX index, no label values read; other historical exposure may remain unknown.','scorer':'src/score_rich_investigation.py','semantic_review':'PENDING_REVIEW; never automated PASS as semantic correction','live_execution':'NOT_AUTHORIZED; no guarded live runner or verified account/project budget in this offline preparation','training':False,'labels_read':False,'api_calls':0,'old_artifacts_unchanged':True,'initial_draft_token_cap_note':'lossless tabular formatting and 100k local cap fixed offline after 60k preflight overflow, identical B/C and no data removed'}
dump(O/'STATUS.json',status);dump(O/'SHA256.json',{str(p.relative_to(O)):sha(p) for p in sorted(O.rglob('*')) if p.is_file()});print(json.dumps({'status':status,'budget':budget},indent=2))
