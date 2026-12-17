#!/usr/bin/env python3
"""Freeze post-hoc Fan-in pattern rank analysis, without inspecting labels."""
import hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'outputs/amlworld_fanin_pattern_rank_contract_v1'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
assert not O.exists()
f={'patterns':R/'outputs/amlworld_cycle_pattern_truth_audit_v2/SHA256.json','scores':R/'outputs/amlworld_ocpm_rich_v3_development_results_v1/OOF_SCORES.parquet','split':R/'outputs/amlworld_phase3_first_paired_v1/split_assignment.parquet','truth':R/'outputs/amlworld_phase3_first_paired_v1/candidate_truth.parquet'}
plan={'status':'POST_HOC_EXPLORATORY_NOT_INDEPENDENT','population':'original 60,663 Phase3 fan-in candidate accounts; original OOF ranks retained','patterns':'exact-unique-matched FAN-IN blocks; center must be sole target and at least 3 distinct source accounts, fully within 2022-09-02..2022-09-18 16:19 exclusive','boundary':'overlapping partial blocks or ambiguous/non-fanin blocks are excluded from complete-pattern participant ground truth; center with both complete and partial remains a documented positive; otherwise partial center flagged UNKNOWN','labels':'documented complete FAN-IN focal positive vs not-in-complete-listed-block as listing-only proxy; unlisted not necessarily non-laundering, non-FAN-IN, or complete truth','rank':'score descending, account_id ascending tie break, entire frozen candidate population','models':['PRIMARY_GFP','PRIMARY_M0','PRIMARY_M3_rich'],'budget':[10,100,3033],'metrics':'documented positive candidate coverage; center ranks and normalized ranks; number of centers within fixed K, percentage of listed eligible positives; listed-only AP treating nonlisted as proxy negative excluding unresolved-only centers, explicitly not original target or independent test','grouping':'original fold/account+documented Entity; plus common pattern, documented owner, shared sender and direct physical transactions among relevant centers as stronger dependence diagnostics; no claim statistical independence','no_training':True,'no_api':True,'no_source_changes':True,'source_sha256':{k:sha(v) for k,v in f.items()}}
O.mkdir(mode=0o700);(O/'CONTRACT.json').write_text(json.dumps(plan,indent=2,ensure_ascii=False)+'\n');(O/'SHA256.json').write_text(json.dumps({'CONTRACT.json':sha(O/'CONTRACT.json')},indent=2)+'\n');print('Frozen',sha(O/'CONTRACT.json'))
