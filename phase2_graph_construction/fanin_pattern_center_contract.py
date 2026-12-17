#!/usr/bin/env python3
"""Correct premature 3-sender restriction on FAN-IN pattern blocks."""
import hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parents[1];OLD=R/'outputs/amlworld_fanin_pattern_rank_contract_v1';O=R/'outputs/amlworld_fanin_pattern_rank_contract_v2';D=R/'outputs/amlworld_fanin_documented_pattern_rank_audit_v1'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
assert not O.exists();x=json.loads((OLD/'CONTRACT.json').read_text());x['status']='POST_HOC_CORRECTION_PATTERN_CENTER_VS_STRUCTURAL_CANDIDATE';x['patterns']='all source-labeled FAN-IN blocks; unique receiver and exact unambiguous transaction matching; count block senders descriptively; fully within evaluation window';x['correction_reason']='The >=3 distinct sender rule applies to Phase3 candidate account in the target window, not to every Pattern block. Source FAN-IN blocks may contain only one or two documented transactions. Extract all uniquely identified centers and then intersect frozen candidate roster.';x['prior_contract_sha256']=sha(OLD/'CONTRACT.json');x['prior_preliminary_results_sha256']=sha(D/'SUMMARY.json');x['prior_result_preserved']=True
O.mkdir(mode=0o700);(O/'CONTRACT.json').write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n');(O/'SHA256.json').write_text(json.dumps({'CONTRACT.json':sha(O/'CONTRACT.json')},indent=2)+'\n');print('Frozen corrected contract',sha(O/'CONTRACT.json'))
