"""Freeze actual outputs, rank structurally, score ledger facts, make blind packets; no AML labels."""
import hashlib,hmac,json,math,secrets
from pathlib import Path
from runpy import run_path
R=Path(__file__).resolve().parents[1];F=R/'outputs/amlworld_rich_process_investigation_frozen_v4';C=R/'outputs/amlworld_rich_investigation_live_contract_v1';L=R/'outputs/amlworld_rich_investigation_live_v1';O=R/'outputs/amlworld_rich_investigation_postgeneration_v1'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n')
def content(raw):
 out=[]
 for z in raw.get('output',[]):
  if z.get('type')=='message' and z.get('role')=='assistant':out += [x['text'] for x in z.get('content',[]) if x.get('type')=='output_text']
 return out[0] if len(out)==1 else None
assert not O.exists();assert read(L/'STATUS.json')['state']=='GENERATION_COMPLETE';assert read(L/'PILOT_GATE.json')['passed']
for base in (F,C):
 for k,v in read(base/'SHA256.json').items():assert sha(base/k)==v,k
plan=read(C/'EXECUTION_PLAN_CUSTODIAN_ONLY.json');assert len(plan)==96
manifest=[]
for row in plan:
 case,arm=row['case'],row['arm'];result=L/'ledger'/case/arm/'RESULT.json';raw=L/'raw'/case/(arm+'.json');z=read(result);assert sha(raw)==z['raw_sha256'];assert sha(F/'requests'/case/(arm+'.json'))==row['request_sha256'];manifest.append({'case':case,'arm':arm,'stage':row['stage'],'state':z['state'],'raw_sha256':sha(raw),'result_sha256':sha(result),'request_sha256':row['request_sha256'],'usage':z.get('usage'),'confirmed_usd':z['confirmed_usd'],'unconfirmed_usd':z['unconfirmed_usd']})
assert len(manifest)==96 and len({(x['case'],x['arm']) for x in manifest})==96
O.mkdir();save(O/'RAW_OUTPUT_MANIFEST.json',manifest);(O/'RAW_OUTPUT_MANIFEST_SHA256.txt').write_text(sha(O/'RAW_OUTPUT_MANIFEST.json')+'\n')
# Only ledger-derived factual Oracle is opened; no AML account or transaction labels.
oracle=read(F/'evaluator_only/ORACLE.json');schema=read(F/'OUTPUT_SCHEMA.json');score=run_path(str(R/'src/score_rich_investigation.py'))['score'];auto=[];priorities={arm:{} for arm in ('B','C')};answers={}
for m in manifest:
 case,arm=m['case'],m['arm'];raw=read(L/'raw'/case/(arm+'.json'));text=content(raw);entry={'case':case,'arm':arm,'provider_state':m['state'],'priority_eligible':False,'evidence_eligibility':'PENDING_SEMANTIC_REVIEW','automatic':None}
 if raw.get('status')=='completed' and text is not None:
  try:
   obj=json.loads(text,parse_constant=lambda x:(_ for _ in ()).throw(ValueError('nonfinite')));s=obj['investigation']['priority_score'];assert obj['case_id']==case and isinstance(s,(int,float)) and not isinstance(s,bool) and math.isfinite(s) and 0<=s<=100;priorities[arm][case]=s;entry['priority_eligible']=True;entry['priority_score']=s;answers[(case,arm)]=obj
  except (ValueError,TypeError,KeyError,AssertionError):pass
  entry['automatic']=score(text,case,oracle[case],schema)
  if not entry['automatic'].get('schema_valid') or entry['automatic'].get('invalid_txids') or entry['automatic'].get('invalid_scope_ids'):entry['evidence_eligibility']='STRUCTURAL_ISSUE_AND_SEMANTIC_PENDING'
 auto.append(entry)
save(O/'AUTOMATIC_FACTUAL_AND_ELIGIBILITY.json',{'entries':auto,'semantic_review':'PENDING_REVIEW','aml_labels_accessed':False,'automatic_factual_is_secondary':True})
baselines=read(C/'BASELINE_48_CUSTODIAN_ONLY.json');cases={x['case'] for x in baselines['M0']};assert len(cases)==48
def ten(d,eligible):
 if len(eligible)<20:return {'status':'UNAVAILABLE_LT_20_VALID','eligible_count':len(eligible)}
 top=sorted(eligible,key=lambda k:(-d[k],k))[:10];bottom=sorted(eligible-set(top),key=lambda k:(d[k],k))[:10];assert not set(top)&set(bottom)
 return {'status':'OK','eligible_count':len(eligible),'top10':top,'bottom10':bottom,'score_ties_exist':len({d[k] for k in eligible})<len(eligible)}
bd={k:{z['case']:z['score'] for z in baselines[k]} for k in ('M0','M3_rich')};valid={a:set(priorities[a]) for a in ('B','C')};matched=valid['B']&valid['C'];ranking={'planned_48':48,'structurally_valid':{a:len(v) for a,v in valid.items()},'matched_valid':len(matched),'official_48_available':all(valid[a]==cases for a in ('B','C')),'official_48':{},'per_arm_available':{},'matched_exploratory':{},'policy':'priority eligibility independent of scope and evidence errors; score desc or asc with runtime_id ascending ties; bottom excludes top; no AML labels'}
if ranking['official_48_available']:
 for arm in ('B','C'):ranking['official_48'][arm]=ten(priorities[arm],cases)
 for arm in ('M0','M3_rich'):ranking['official_48'][arm]=ten(bd[arm],cases)
for arm in ('B','C'):ranking['per_arm_available'][arm]=ten(priorities[arm],valid[arm])
for arm in ('B','C'):ranking['matched_exploratory'][arm]=ten(priorities[arm],matched)
for arm in ('M0','M3_rich'):ranking['matched_exploratory'][arm]=ten(bd[arm],matched)
save(O/'PRIORITY_RANKINGS_CUSTODIAN_ONLY.json',ranking);(O/'PRIORITY_RANKINGS_SHA256.txt').write_text(sha(O/'PRIORITY_RANKINGS_CUSTODIAN_ONLY.json')+'\n')
# Blind individual review packets; secret mapping is not delivered to reviewers.
secret=secrets.token_bytes(32);mapping={};review=[]
for m in manifest:
 key=(m['case'],m['arm']);rid='BR-'+hmac.new(secret,('|'.join(key)).encode(),hashlib.sha256).hexdigest()[:20].upper();mapping[rid]={'case':key[0],'arm':key[1]};v=answers.get(key)
 if v is None:continue
 common=json.loads(read(F/'requests'/key[0]/'B.json')['input'])['common'];oo=oracle[key[0]];replace=lambda z:json.loads(json.dumps(z,ensure_ascii=False).replace(key[0],'BLIND_CASE'))
 packet={'review_id':rid,'single_response':replace(v),'ledger_context':replace(common),'ledger_oracle':replace(oo),'review_instructions':'Evaluate this response alone against the ledger. Evidence interpretation M1/M2, unsupported adoption, unjustified exclusion, counterevidence and next checks require explicit response quote and transaction/scope proof. No opposite condition response or AML label. Review type AUTOMATED_LLM unless actually reviewed by a human. Do not infer arm from formatting.'}
 path=O/'blind_review'/f'{rid}.json';save(path,packet);review.append({'review_id':rid,'sha256':sha(path)})
save(O/'custodian_only'/'REVIEW_MAPPING.json',mapping);save(O/'BLIND_REVIEW_MANIFEST.json',review)
save(O/'SUMMARY.json',{'responses':len(manifest),'completed':sum(x['state']=='COMPLETE' for x in manifest),'pilot_passed':True,'primary_semantic_metrics':'PENDING_REVIEW','matched_valid_scores':len(matched),'official_48_available':ranking['official_48_available'],'blind_packets':len(review),'labels_accessed':False,'api_calls':0,'raw_manifest_sha256':sha(O/'RAW_OUTPUT_MANIFEST.json'),'ranking_sha256':sha(O/'PRIORITY_RANKINGS_CUSTODIAN_ONLY.json')})
save(O/'SHA256.json',{str(p.relative_to(O)):sha(p) for p in sorted(O.rglob('*')) if p.is_file()});print(json.dumps(read(O/'SUMMARY.json'),indent=2))
