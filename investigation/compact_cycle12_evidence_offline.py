#!/usr/bin/env python3
"""Losslessly encode saved Cycle-12 evidence; never call an API or search paths."""
import hashlib,json,sys
from pathlib import Path
import tiktoken
R=Path(__file__).resolve().parents[1]; V=R/'outputs/amlworld_cycle12_evidence_investigation_offline_v1'; O=R/'outputs/amlworld_cycle12_evidence_investigation_compact_offline_v2'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ser(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def dump(p,x):p.write_bytes(ser(x)+b'\n')
def freeze():
 assert not O.exists()
 old=json.loads((V/'MANIFEST.json').read_text());assert old['case_count']==28 and old['requests']==56 and old['generated_model_responses']==0
 d={'status':'LOSSLESS_PRESENTATION_RULE_FROZEN_BEFORE_TRANSFORMATION','source_contract':str((V/'CONTRACT.json').relative_to(R)),'source_sha256_manifest':sha(V/'SHA256.json'),'source_builder_manifest':sha(V/'MANIFEST.json'),'transform_script_sha256':sha(Path(__file__)),'cases':'same frozen 12-feature model top28; no reselection','common_inputs':'exactly identical common object and B request to previous version','path_catalog_encoding':'Each saved path encoded as [physical TX ID sequence in temporal order, variant dictionary index or null]; account sequence reconstructs exactly from sender account of each corresponding ledger row; common ledger preserves all original TX details. Dictionary retains exact original variant signatures. No path or transaction removed.','role_pairs_encoding':'For each of focal_SR, focal_RS, peer_RS, a row [documented-ownership-array account index,first physical TX ID,second physical TX ID,gap minutes,comparable flag,amount ratio]. Group determines roles. Null values kept exactly. Common ledger and documented-ownership order unchanged. No pair removed.','all_other_fields':'exactly retained; no numeric rounding, no use of training imputation, no new evidence or output conclusions','reversibility':'assert exact round-trip of every path and every deduplicated role pair on all 28 inputs before marking ready','length_rule':'same frozen local o200k_base 100000 input tokens + 8192 planned output; estimate only, not verified provider context; overflow marked, never truncated','no_api':True,'no_labels':True,'no_fitting':True}
 O.mkdir(mode=0o700);dump(O/'CONTRACT.json',d);dump(O/'CONTRACT_SHA256.json',{'CONTRACT.json':sha(O/'CONTRACT.json')});print('LOSSLESS FORMAT FROZEN',flush=True)
def build():
 assert not (O/'MANIFEST.json').exists();d=json.loads((O/'CONTRACT.json').read_text());assert sha(O/'CONTRACT.json')==json.loads((O/'CONTRACT_SHA256.json').read_text())['CONTRACT.json']
 assert sha(V/'SHA256.json')==d['source_sha256_manifest'] and sha(V/'MANIFEST.json')==d['source_builder_manifest'] and sha(Path(__file__))==d['transform_script_sha256']
 for p,h in json.loads((V/'SHA256.json').read_text()).items():assert sha(V/p)==h,p
 for folder in ['requests','oracle','examples']:(O/folder).mkdir()
 en=tiktoken.get_encoding('o200k_base'); rr=[]; previous=json.loads((V/'READINESS.json').read_text())
 for row in previous:
  case=row['case_id']; b=json.loads((V/'requests'/f'{case}_B.json').read_text());c=json.loads((V/'requests'/f'{case}_C.json').read_text());assert b['input']['common']==c['input']['common']
  common=c['input']['common'];ev=c['input']['verified_process_evidence'];ledger={x['txid']:x for x in common['ledger_physical_transactions']};owner=common['documented_ownership'];accountidx={x['account_id']:i for i,x in enumerate(owner)}
  variants=[];vindex={}; pc=[]
  for p in ev['path_catalog_all_saved_paths']:
   signature=p['path_variant_signature'];key=json.dumps(signature,separators=(',',':'));idx=None
   if signature is not None:
    if key not in vindex:vindex[key]=len(variants);variants.append(signature)
    idx=vindex[key]
   assert [ledger[t]['sender_account'] for t in p['physical_txids']]==p['path_accounts_in_order']
   pc.append([p['physical_txids'],idx])
  pairs={}
  for group,items in ev['deduplicated_role_pairs'].items():
   encoded=[]
   for x in items:
    assert x['roles']==group.split('_')[1]
    encoded.append([accountidx[x['account_id']],x['first_txid'],x['second_txid'],x['gap_minutes'],x['same_currency_positive_amount_comparable'],x['amount_min_max_ratio']])
   pairs[group]=encoded
  # Decode independently of the encoding loop and assert exact identity.
  decoded_paths=[{'physical_txids':z[0],'path_accounts_in_order':[ledger[t]['sender_account'] for t in z[0]],'path_variant_signature':None if z[1] is None else variants[z[1]]} for z in pc]
  assert decoded_paths==ev['path_catalog_all_saved_paths']
  decoded_pairs={}
  for group,items in pairs.items():
   decoded_pairs[group]=[{'account_id':owner[x[0]]['account_id'],'first_txid':x[1],'second_txid':x[2],'roles':group.split('_')[1],'gap_minutes':x[3],'same_currency_positive_amount_comparable':x[4],'amount_min_max_ratio':x[5]} for x in items]
  assert decoded_pairs==ev['deduplicated_role_pairs']
  del ev['path_catalog_all_saved_paths'];del ev['deduplicated_role_pairs']
  ev['path_variant_dictionary']=variants;ev['path_catalog_compact']={'schema':['physical_txids_in_order','path_variant_dictionary_index_or_null'],'rows':pc,'account_sequence_reconstruction':'sender_account from common ledger for each physical TX in the listed order'}
  ev['role_pairs_compact']={'schema':['documented_ownership_array_index','first_physical_txid','second_physical_txid','gap_minutes','same_currency_positive_amount_comparable','amount_min_max_ratio'],'groups':pairs,'role_semantics':'focal_SR = send then receive; focal_RS and peer_RS = receive then send; index resolves into common documented_ownership array'}
  c['input']['verified_process_evidence']=ev
  statuses={}
  for arm,req in [('B',b),('C',c)]:
   q=O/'requests'/f'{case}_{arm}.json';dump(q,req);nt=len(en.encode(ser(req).decode()));statuses[arm]={'input_tokens_o200k_approx':nt,'status':'BLOCKED_LENGTH' if nt>100000 else 'READY_OFFLINE_MODEL_ACCESS_UNVERIFIED','sha256':sha(q)}
  assert b['input']['common']==c['input']['common']; assert set(b['input'])=={'common'} and set(c['input'])=={'common','verified_process_evidence'}
  (O/'oracle'/f'{case}.json').write_bytes((V/'oracle'/f'{case}.json').read_bytes())
  row['B']=statuses['B'];row['C']=statuses['C'];row['lossless_path_and_pair_roundtrip']='PASS';rr.append(row)
 (O/'ROSTER_CUSTODIAN.json').write_bytes((V/'ROSTER_CUSTODIAN.json').read_bytes());(O/'EVALUATION_CONTRACT.json').write_bytes((V/'EVALUATION_CONTRACT.json').read_bytes());dump(O/'READINESS.json',rr)
 example=next(x for x in rr if x['saved_paths']>0 and x['C']['status'].startswith('READY'))
 for arm in ['B','C']:(O/'examples'/f'EXAMPLE_{arm}.json').write_bytes((O/'requests'/f"{example['case_id']}_{arm}.json").read_bytes())
 old=json.loads((V/'MANIFEST.json').read_text());stats=[x[arm]['status'] for x in rr for arm in ('B','C')]
 manifest={**old,'status':'OFFLINE_INPUTS_COMPLETE_REQUIRES_INDEPENDENT_VALIDATION_AND_PAID_AUTHORIZATION','source_uncompressed_v1':str(V.relative_to(R)),'ready_requests':sum(x.startswith('READY') for x in stats),'blocked_length_requests':sum(x=='BLOCKED_LENGTH' for x in stats),'max_B_tokens':max(x['B']['input_tokens_o200k_approx'] for x in rr),'max_C_tokens':max(x['C']['input_tokens_o200k_approx'] for x in rr),'lossless_roundtrip_all_cases':True,'example_case':example['case_id'],'no_truncation':True}
 dump(O/'MANIFEST.json',manifest);files=[p for p in O.rglob('*') if p.is_file() and p.name!='SHA256.json'];dump(O/'SHA256.json',{str(p.relative_to(O)):sha(p) for p in sorted(files)});print(json.dumps(manifest,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':
 if sys.argv[1:]==['--freeze']:freeze()
 elif sys.argv[1:]==['--build']:build()
 else:raise SystemExit('use --freeze or --build')
