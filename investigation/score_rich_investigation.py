"""Offline objective grader. Semantic H2/H3 stays PENDING_REVIEW."""
import argparse,json
from pathlib import Path
import jsonschema
R=Path(__file__).resolve().parents[1];F=R/'outputs/amlworld_rich_process_investigation_frozen_v4'
def read(p):return json.loads(Path(p).read_text(),parse_constant=lambda x:(_ for _ in ()).throw(ValueError('nonfinite JSON')))
def check_supported(cid,ids,e):
 if cid=='Q1':return any(set(pair)<=ids for pair in e['Q1_sender_rs_tx_pairs'])
 if cid=='Q2':return any(int(out) in ids and len(ids&set(anchors))>=2 for out,anchors in e['Q2_unique_shared_outbound_and_anchors'].items())
 if cid=='Q3':
  anchor=e['Q3_anchor_tx_by_sender']
  return any(sum(bool(ids&set(anchor.get(a,[]))) for a in senders)>=2 for senders in e['Q3_documented_owner_to_accounts'].values())
 if cid=='Q5':return any({r['anchor_a'],r['anchor_b']}<=ids for r in e['Q5_repeat_witnesses'])
 if cid=='Q6':return bool(ids&set(e['Q6_direct_fx_txids']))
 return False
def score(response,case_id,oracle,schema):
 result={'case_id':case_id,'json_valid':False,'schema_valid':False,'verdicts':{},'invalid_txids':[],'invalid_scope_ids':[],'semantic_review':'PENDING_REVIEW','H2_H3':'PENDING_REVIEW'}
 try:
  z=json.loads(response,parse_constant=lambda x:(_ for _ in ()).throw(ValueError('nonfinite JSON')))
  result['json_valid']=True;jsonschema.Draft202012Validator(schema).validate(z);result['schema_valid']=True
  if z['case_id']!=case_id:raise ValueError('case_id mismatch')
  claims=z['claims'];ids=[x['id'] for x in claims]
  if sorted(ids)!=['Q1','Q2','Q3','Q4','Q5','Q6']:raise ValueError('duplicate or missing claim IDs')
  domain=set(oracle['evidence_domain_txids']);scope=oracle['scope_id'];alltx=[]
  for x in claims:
   cid=x['id'];cited=set(x['supporting_txids']);opposed=set(x['opposing_txids']);alltx+=list(x['supporting_txids'])+list(x['opposing_txids']);invalid=(cited|opposed)-domain;badsc=set(x['scope_ids'])-{scope};result['invalid_txids']+=sorted(invalid);result['invalid_scope_ids']+=sorted(badsc)
   verdict_correct=x['verdict']==oracle['verdicts'][cid]
   if x['verdict']=='SUPPORTED':evidence_ok=check_supported(cid,cited,oracle['objective_evidence'])
   else:evidence_ok=scope in x['scope_ids']
   result['verdicts'][cid]={'expected':oracle['verdicts'][cid],'actual':x['verdict'],'verdict_correct':verdict_correct,'objective_citation_pattern_ok':evidence_ok and not invalid and not badsc}
  result['invalid_txids']=sorted(set(result['invalid_txids']));result['invalid_scope_ids']=sorted(set(result['invalid_scope_ids']));result['verdict_correct_count']=sum(x['verdict_correct'] for x in result['verdicts'].values());result['verdict_denominator']=6;result['objective_citation_ok_count']=sum(x['objective_citation_pattern_ok'] for x in result['verdicts'].values());result['cited_tx_references']=len(alltx);result['valid_tx_references']=sum(x in domain for x in alltx);result['automatic_full_pass']=result['verdict_correct_count']==6 and result['objective_citation_ok_count']==6
 except (ValueError,KeyError,TypeError,jsonschema.ValidationError) as e:result['error']=str(e)[:500]
 return result
def main():
 p=argparse.ArgumentParser();p.add_argument('--response',required=True);p.add_argument('--case',required=True);p.add_argument('--output',required=True);a=p.parse_args();oracle=read(F/'evaluator_only/ORACLE.json');assert a.case in oracle
 dest=Path(a.output);assert not dest.exists(),'refuse overwrite';result=score(Path(a.response).read_text(),a.case,oracle[a.case],read(F/'OUTPUT_SCHEMA.json'));dest.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
