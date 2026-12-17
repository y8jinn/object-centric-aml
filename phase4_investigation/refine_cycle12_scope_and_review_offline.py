#!/usr/bin/env python3
"""Disambiguate pre-existing NULL states; prepare same reviewer reference per case."""
import hashlib,json,sys
from pathlib import Path
import tiktoken
R=Path(__file__).resolve().parents[1]; V=R/'outputs/amlworld_cycle12_evidence_investigation_compact_offline_v2';O=R/'outputs/amlworld_cycle12_evidence_investigation_ready_offline_v3'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ser(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def dump(p,x):p.write_bytes(ser(x)+b'\n')
def read(p):return json.loads(p.read_text())
def freeze():
 assert not O.exists();assert read(V/'VALIDATION.json')['status']=='PASS_OFFLINE_ONLY'
 contract={'status':'TYPED_SCOPE_AND_EQUAL_REVIEW_REFERENCE_FROZEN_BEFORE_REFINEMENT','source':'existing compact 28 paired requests; no response generated','source_manifest_sha256':sha(V/'SHA256.json'),'source_validation_sha256':sha(V/'VALIDATION.json'),'script_sha256':sha(Path(__file__)),'scope_states':'Distinguish search incomplete, observed value, bounded zero, missing ownership, no counterpart, no relevant role pairs, no currency-comparable pair and no disjoint comparison opportunity; derive only from saved path/pair catalog, source completeness and documented ownership. Do not change source values or path data.','review_reference':'one common ledger and evidence reference per account, identical regardless of which arm answer will be reviewed. Do not add AML truth, ranks, scores or a model decision. Individual review input is only current response plus this case reference; blind arm label and other responses. Representation may reveal arm.','response_contract':'schema formalizes the already supplied existing investigation response contract; it does not change the investigation instructions or content.','no_reselection':True,'no_paths_added':True,'no_api':True,'no_training':True,'no_aml_labels':True}
 O.mkdir(mode=0o700);dump(O/'CONTRACT.json',contract);dump(O/'CONTRACT_SHA256.json',{'CONTRACT.json':sha(O/'CONTRACT.json')});print('SCOPE AND REVIEW CONTRACT FROZEN',flush=True)
def build():
 assert not (O/'MANIFEST.json').exists();d=read(O/'CONTRACT.json');assert sha(O/'CONTRACT.json')==read(O/'CONTRACT_SHA256.json')['CONTRACT.json']
 assert sha(V/'SHA256.json')==d['source_manifest_sha256'] and sha(V/'VALIDATION.json')==d['source_validation_sha256'] and sha(Path(__file__))==d['script_sha256']
 for n,h in read(V/'SHA256.json').items():assert sha(V/n)==h
 for folder in ['requests','oracle','review_reference','examples']:(O/folder).mkdir()
 enc=tiktoken.get_encoding('o200k_base'); rows=[];state_counts={}
 for row in read(V/'READINESS.json'):
  case=row['case_id'];b=read(V/'requests'/f'{case}_B.json');c=read(V/'requests'/f'{case}_C.json');oracle=read(V/'oracle'/f'{case}.json')
  common=b['input']['common'];assert common==c['input']['common'];ev=c['input']['verified_process_evidence'];vals=ev['feature_values'];pairs=ev['role_pairs_compact']['groups'];ledger={x['txid']:x for x in common['ledger_physical_transactions']};owners={x['account_id']:x['documented_entity_id'] for x in common['documented_ownership']}
  paths=ev['path_catalog_compact']['rows'];search=bool(vals['cyx_search_complete']);focus=common['focal_account']
  counterparty={ledger[t]['sender_account'] for seq,_ in paths for t in seq if ledger[t]['sender_account']!=focus}
  owner_missing=any(not owners.get(ledger[t]['sender_account']) for seq,_ in paths for t in seq)
  windows=sorted([(ledger[seq[0]]['timestamp'],ledger[seq[-1]]['timestamp'],seq) for seq,_ in paths],key=lambda x:(x[1],x[0],x[2]))
  last=None;nonoverlap=0
  for start,end,seq in windows:
   if last is None or start>last:nonoverlap+=1;last=end
  comparable=sum(x[4] is True for x in pairs['peer_RS']);states={}
  for n,v in vals.items():
   if n=='cyx_search_complete':state='OBSERVED_SEARCH_STATUS'
   elif not search:state='UNKNOWN_INCOMPLETE_SEARCH' if v is None else 'OBSERVED_LOWER_BOUND_PARTIAL_SEARCH'
   elif v is not None:
    if n=='cyx_same_variant_disjoint_windows':state='OBSERVED_MATCH_IN_DECLARED_SCOPE' if v==1 else 'VERIFIED_NO_MATCH_IN_DECLARED_RETAINED_SCOPE'
    elif n=='cyx_focal_RS_pair_count_lower' and v==0:state='NO_OBSERVED_MATCH_IN_DECLARED_RETAINED_SCOPE'
    else:state='OBSERVED_VALUE_IN_DECLARED_SCOPE'
   elif n=='cyx_same_variant_disjoint_windows':state='UNKNOWN_MISSING_DOCUMENTED_OWNER' if owner_missing else 'NO_DISJOINT_COMPARISON_OPPORTUNITY' if nonoverlap<2 else 'UNKNOWN_OTHER'
   elif n=='cyx_counterparty_entities_per_account':state='UNKNOWN_MISSING_DOCUMENTED_OWNER' if any(not owners.get(a) for a in counterparty) else 'NO_ELIGIBLE_COUNTERPARTY' if not counterparty else 'UNKNOWN_OTHER'
   elif n=='cyx_structural_variants_lower':state='UNKNOWN_MISSING_DOCUMENTED_OWNER' if owner_missing else 'UNKNOWN_OTHER'
   elif n in ('cyx_focal_SR_pair_fraction','cyx_focal_SR_gap_median_min') and not pairs['focal_SR'] and (n.endswith('median_min') or not pairs['focal_RS']):state='NO_ELIGIBLE_ROLE_PAIRS'
   elif n in ('cyx_peer_RS_gap_median_min','cyx_peer_same_currency_fraction') and not pairs['peer_RS']:state='NO_ELIGIBLE_ROLE_PAIRS'
   elif n=='cyx_peer_comparable_amount_ratio_median' and comparable==0:state='NO_CURRENCY_COMPARABLE_AMOUNT_PAIRS'
   else:state='UNKNOWN_OTHER'
   states[n]=state;state_counts[state]=state_counts.get(state,0)+1
  assert all((v is None)==(states[n].startswith('UNKNOWN') or states[n].startswith('NO_') and states[n] not in ['NO_OBSERVED_MATCH_IN_DECLARED_RETAINED_SCOPE']) for n,v in vals.items() if n!='cyx_search_complete'),(case,states)
  ev['feature_states']=states;ev['status_legend']={'OBSERVED_LOWER_BOUND_PARTIAL_SEARCH':'observed lower bound only, not complete absence','NO_DISJOINT_COMPARISON_OPPORTUNITY':'fewer than two strictly disjoint observed windows; no conclusion about recurrence','VERIFIED_NO_MATCH_IN_DECLARED_RETAINED_SCOPE':'no matching variant among eligible compared saved paths in completed declared search; not a global or criminal absence claim','UNKNOWN_MISSING_DOCUMENTED_OWNER':'owner not documented for at least one participating path account','UNKNOWN_INCOMPLETE_SEARCH':'original search or retained-source enumeration incomplete','NO_ELIGIBLE_ROLE_PAIRS':'no qualifying role pairs in completed declared source; undefined statistic remains NULL','NO_CURRENCY_COMPARABLE_AMOUNT_PAIRS':'no same-currency positive-amount peer pair in declared source; amount ratio remains NULL','NO_OBSERVED_MATCH_IN_DECLARED_RETAINED_SCOPE':'zero matching observed role pairs in completed declared source; not absence beyond scope','UNKNOWN_OTHER':'state cannot be further resolved from frozen data'}
  oracle['feature_states']=states;c['input']['verified_process_evidence']=ev
  statuses={}
  for arm,req in [('B',b),('C',c)]:
   path=O/'requests'/f'{case}_{arm}.json';dump(path,req);tokens=len(enc.encode(ser(req).decode()));statuses[arm]={'input_tokens_o200k_approx':tokens,'status':'BLOCKED_LENGTH' if tokens>100000 else 'READY_OFFLINE_MODEL_ACCESS_UNVERIFIED','sha256':sha(path)}
  dump(O/'oracle'/f'{case}.json',oracle)
  # One condition-neutral reviewer reference used for either individual response.
  reference={'case_id':case,'common_source_facts':common,'independently_verified_observations':ev,'ledger_fact_key_and_core_opportunities':oracle,'review_note':'This is an evaluator-only factual reference for either response. It does not disclose arm, model scores, AML labels, previous judgments, or a final investigation decision.'}
  dump(O/'review_reference'/f'{case}.json',reference)
  row['B']=statuses['B'];row['C']=statuses['C'];row['typed_states_refined']=True;row['unknown_other_count']=sum(s=='UNKNOWN_OTHER' for s in states.values());rows.append(row)
 (O/'ROSTER_CUSTODIAN.json').write_bytes((V/'ROSTER_CUSTODIAN.json').read_bytes());(O/'EVALUATION_CONTRACT.json').write_bytes((V/'EVALUATION_CONTRACT.json').read_bytes());dump(O/'READINESS.json',rows)
 schema={'type':'object','additionalProperties':False,'required':['observations','supporting_evidence','counter_evidence','plausible_alternatives','uncertainties','investigation_handoff'],'properties':{'observations':{'type':'array','items':{'type':'object','additionalProperties':False,'required':['claim','txids','accounts','scope_id','limits'],'properties':{'claim':{'type':'string'},'txids':{'type':'array','items':{'type':'integer'}},'accounts':{'type':'array','items':{'type':'string'}},'scope_id':{'type':'string'},'limits':{'type':'string'}}}},'supporting_evidence':{'type':'array','items':{'type':'string'}},'counter_evidence':{'type':'array','items':{'type':'string'}},'plausible_alternatives':{'type':'array','items':{'type':'string'}},'uncertainties':{'type':'array','items':{'type':'string'}},'investigation_handoff':{'type':'object','additionalProperties':False,'required':['assessment','reasoning','next_checks'],'properties':{'assessment':{'type':'string'},'reasoning':{'type':'string'},'next_checks':{'type':'array','items':{'type':'string'}}}}}}
 dump(O/'OUTPUT_JSON_SCHEMA.json',schema)
 review={'status':'PENDING_RESPONSE_AND_REVIEWER_APPROVAL','instruction':'Assess one response against the condition-neutral ledger factual reference and the frozen evaluation contract. Cite the exact response text and physical TX or scope for any error. Do not infer the presentation arm; do not infer account guilt or benignity; hypotheses explicitly marked uncertain are not established claims. Apply M0/M1/M2, unsupported suspicion, unjustified exclusion, valid evidence retention, counter-evidence handling and investigation action quality separately. Use NOT_ASSESSABLE where evidence is insufficient; M2 requires actual use in reasoning or action. Review one response at a time and freeze all individual reviews before arm linking.','response_placeholder':'REPLACE_WITH_ONE_FROZEN_RESPONSE_AFTER_GENERATION','reference_placeholder':'LOAD_SAME_CASE_REVIEW_REFERENCE_FOR_EITHER_ARM','evaluation_model':'NOT_SELECTED','prior_reviews':'EXCLUDED','labels_and_ranks':'EXCLUDED','other_response':'EXCLUDED','human_expert':'NOT_ASSUMED','presentation_blinding_limit':'response wording or compact structures can reveal condition'}
 dump(O/'BLIND_REVIEW_TEMPLATE.json',review)
 ex=next(x for x in rows if x['saved_paths']>0 and x['C']['status'].startswith('READY'))
 for arm in ['B','C']:(O/'examples'/f'EXAMPLE_{arm}.json').write_bytes((O/'requests'/f"{ex['case_id']}_{arm}.json").read_bytes())
 m=read(V/'MANIFEST.json');m.update({'status':'OFFLINE_PACKETS_PREPARED_INDEPENDENT_VALIDATION_PENDING','source_compact_v2':str(V.relative_to(R)),'typed_scope_states_refined':True,'unknown_other_features':sum(x['unknown_other_count'] for x in rows),'typed_state_counts':state_counts,'ready_requests':sum(x[a]['status'].startswith('READY') for x in rows for a in ['B','C']),'blocked_length_requests':sum(x[a]['status']=='BLOCKED_LENGTH' for x in rows for a in ['B','C']),'max_B_tokens':max(x['B']['input_tokens_o200k_approx'] for x in rows),'max_C_tokens':max(x['C']['input_tokens_o200k_approx'] for x in rows),'same_per_account_blind_review_references':28,'schema_present':True,'example_case':ex['case_id']})
 dump(O/'MANIFEST.json',m);dump(O/'SHA256.json',{str(p.relative_to(O)):sha(p) for p in sorted(O.rglob('*')) if p.is_file() and p.name!='SHA256.json'});print(json.dumps(m,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':
 if sys.argv[1:]==['--freeze']:freeze()
 elif sys.argv[1:]==['--build']:build()
 else:raise SystemExit('use --freeze or --build')
