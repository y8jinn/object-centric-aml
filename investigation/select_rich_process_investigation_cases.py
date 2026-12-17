"""Label-blind 48-account selection for a separate retrospective investigation."""
import hashlib,json,re
from pathlib import Path
import numpy as np,pandas as pd

R=Path(__file__).resolve().parents[1];O=R/'outputs/amlworld_rich_process_investigation_selection_v2';S=R/'outputs/amlworld_ocpm_rich_v3_development_results_v1';P=R/'outputs/amlworld_phase4_abc_investigation_v1';I=R/'outputs/amlworld_ocpm_ablation_v2_inputs_v1'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
assert not O.exists()
for p,h in read(S/'OUTPUT_SHA256.json').items():assert sha(S/p)==h,p
sources={};exposure={}
def add(a,why):exposure.setdefault(a,set()).add(why)
def source(p):sources[str(p.relative_to(R))]=sha(p)
for name in ('development_cases.json','additional_cases.json'):
 p=R/'outputs/amlworld_fanin_phase4_execution_v2/runtime'/name;source(p)
 for x in read(p):add(x['account_id'],'previous_30_investigations')
p=P/'custodian_only/ROSTER.json';source(p)
for x in read(p).values():add(x['account_id'],'previous_40_ABC')
p=R/'outputs/amlworld_fanin_cutoff_decision_pilot_offline_v1/custodian_only/roster.json';source(p)
for x in read(p):add(x['account_id'],'previous_50_cutoff')
p=R/'outputs/amlworld_fanin_phase3_guided_pilot_v1/_work_scope.json';source(p)
for x in read(p)['cases'].values():add(x['account'],'previous_guided_technical')
for name in ('amlworld_interpretation_error_prevention_offline_v1','amlworld_interpretation_error_prevention_offline_v2','amlworld_evidence_claim_validation_pilot_v1'):
 paths=sorted((R/'outputs'/name/'requests').rglob('B.json'));assert paths,name
 for p in paths:
  source(p);z=read(p);v=json.loads(z['input']) if isinstance(z['input'],str) else z['input'];a=v['common']['focal_account'];add(a,name)
# Read only account_id lines, never the prior examples' development labels.
p=R/'outputs/amlworld_ocpm_role_positive_case_evidence_v1/CASES.json';source(p)
with p.open() as f:
 for line in f:
  m=re.match(r'\s*"account_id"\s*:\s*"([^"]+)"',line)
  if m:add(m.group(1),'previous_positive_example')
# This file holds only candidate IDs and transaction witness IDs, no labels.
# Use unordered membership only: the old pair order encoded a positive/negative pairing.
p=R/'outputs/amlworld_fanin_process_priority_diagnosis_v1/evaluator_only/matched_trace_tx_evidence.jsonl';source(p)
known_ids=set()
with p.open() as f:
 for line in f:
  z=json.loads(line);assert not any('label' in k.lower() or 'laundering' in k.lower() for k in z);known_ids.add(z['candidate_id'])
assert len(known_ids)==600
for candidate in known_ids:
 assert candidate.startswith('FI|');add(candidate.split('|',1)[1],'previous_label_based_600_diagnosis')
score=pd.read_parquet(S/'OOF_SCORES.parquet',columns=['candidate_id','account_id','validation_fold','PRIMARY_M0','PRIMARY_M3_rich']);assert len(score)==60663 and score.account_id.is_unique
keys=pd.read_parquet(I/'ROW_KEYS.parquet',columns=['candidate_id','account_id','phase3_rank','validation_fold','group_id']);df=score.merge(keys,on=['candidate_id','account_id','validation_fold'],validate='one_to_one');assert len(df)==60663
ids=df.account_id.to_numpy(str)
def rank(s):
 order=np.lexsort((ids,-df[s].to_numpy()));x=np.empty(len(df),dtype=int);x[order]=np.arange(1,len(df)+1);return x
df['m0_rank']=rank('PRIMARY_M0');df['m3_rank']=rank('PRIMARY_M3_rich');assert np.array_equal(df.m0_rank,df.phase3_rank)
inside0=df.m0_rank<=3033;inside3=df.m3_rank<=3033
groups={'NEW_M3':(~inside0)&inside3,'M0_ONLY':inside0&(~inside3),'BOTH_TOP':inside0&inside3,'BOTH_OUT':(~inside0)&(~inside3)};taken=[];stats={}
for name,mask in groups.items():
 z=df[mask].copy();z['past_exposed']=z.account_id.isin(exposure);eligible=z[~z.past_exposed].copy();eligible['boundary_distance']=(eligible.m0_rank-3033).abs()+(eligible.m3_rank-3033).abs();eligible=eligible.sort_values(['boundary_distance','m0_rank','m3_rank','account_id'],kind='stable');assert len(eligible)>=12
 stats[name]={'population':len(z),'known_exposed_focals':int(z.past_exposed.sum()),'eligible':len(eligible),'selected':12};chosen=eligible.head(12).copy();chosen['selection_group']=name;taken.append(chosen)
out=pd.concat(taken,ignore_index=True);assert len(out)==48 and out.account_id.is_unique
# Runtime IDs are assigned from a deterministic hash, not rank, group or label.
out['runtime_id']=out.account_id.map(lambda a:'RP-'+hashlib.sha256(('RICH-INVESTIGATION-V1|'+a).encode()).hexdigest()[:12].upper());assert out.runtime_id.is_unique
out=out.sort_values('runtime_id').reset_index(drop=True)
O.mkdir();out.to_parquet(O/'ROSTER_CUSTODIAN_ONLY.parquet',index=False)
manifest={'status':'48_CASES_SELECTED_LABEL_BLIND','selection_rule':'four rank-defined groups; exclude known previously investigated focal accounts including the unordered 600-case diagnosis membership (not labels); sort by |M0_rank-3033|+|M3_rank-3033| then M0 rank, M3 rank, account_id; take 12 per group','stats':stats,'known_exposed_focals_total':len(exposure),'exposure_census_sources':sources,'exposure_limit':'focus account census over listed sources; other unknown historical exposures are possible; full train/development population repeatedly exposed. TX/entity/group overlap separately audited.','labels_read':False,'transaction_labels_read':False,'api_calls':0,'training':False,'account_selection_uses_label_values':False,'known_exposure_membership_used_only_for_exclusion':True,'runtime_id_hides_group':True,'m3_rank_is_custodian_only':True,'score_sha256':sha(S/'OOF_SCORES.parquet'),'keys_sha256':sha(I/'ROW_KEYS.parquet'),'script_sha256':sha(Path(__file__)),'roster_sha256':sha(O/'ROSTER_CUSTODIAN_ONLY.parquet')}
(O/'MANIFEST.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n');print(json.dumps({'status':manifest['status'],'groups':stats,'known_exposed_focals':len(exposure),'roster_sha256':manifest['roster_sha256']},indent=2))
