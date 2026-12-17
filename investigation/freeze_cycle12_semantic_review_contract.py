#!/usr/bin/env python3
"""Adapt frozen Fan-in reviewer format to Cycle path variants; no API."""
import hashlib,json
from pathlib import Path
import jsonschema
R=Path(__file__).resolve().parents[1]; F=R/'outputs/amlworld_rich_integrated_review_contract_v4';K=R/'outputs/amlworld_cycle12_four_strata_preexecution_v2';O=R/'outputs/amlworld_cycle12_four_strata_review_contract_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert not O.exists() and json.loads((K/'VALIDATION.json').read_text())['status']=='PASS_LEDGER_KEYS_AND_COST_ARITHMETIC'
schema=json.loads((F/'REVIEW_SCHEMA.json').read_text());enum=schema['properties']['retention_opportunities']['items']['properties']['claim_id']['enum'];assert enum==['Q1','Q2','Q3','Q5','Q6']
schema['properties']['retention_opportunities']['items']['properties']['claim_id']['enum']=['SCOPE','ORDERED_PATH','FOCAL_ROLE','PEER_ROLE','CURRENCY_AMOUNT','DOCUMENTED_OWNER','STRUCTURAL_VARIANT','VARIANT_REPETITION']
jsonschema.Draft202012Validator.check_schema(schema)
text=(F/'SYSTEM_PROMPT.txt').read_text()
before='Q5 exact repetition means eligible disjoint full execution structures under the declared observation/variant contract.'
after='Q5 exact repetition here means the preverified Cycle simple-path signature (hop, focal position, documented-owner equivalence) across eligible disjoint observed path windows; it is not exact isomorphism of a full OCEL execution, economic independence, money laundering, or criminal repetition.'
assert text.count(before)==1;text=text.replace(before,after)
before='Determine which oracle-supported Q1,Q2,Q3,Q5,Q6 are materially relevant in this case, then whether each was actually retained or omitted.'
after='Apply the pre-frozen case key retention_opportunities: score only applicable true opportunities, one per case-family, with the same case key for B and C. For each, determine whether the evidence was actually retained, omitted, or is not assessable; do not assume a cited TX proves its associated claim.'
assert text.count(before)==1;text=text.replace(before,after)
assert 'full execution structures' not in text and 'Q1,Q2,Q3,Q5,Q6' not in text
O.mkdir(mode=0o700);(O/'REVIEW_SCHEMA.json').write_text(json.dumps(schema,sort_keys=True,separators=(',',':'),ensure_ascii=False)+'\n');(O/'SYSTEM_PROMPT.txt').write_text(text)
d={'status':'PRE_RESPONSE_REVIEW_CONTRACT_FROZEN','investigator':'gpt-5.2-2025-12-11 medium max8192','reviewer':'gpt-6.1-sol high max16384, AUTOMATED_LLM, standard tier','review_count_planned':56,'individual_blinding':'no condition name, other response, previous review, AML labels, pattern truth, score or rank; style can reveal condition','rules':'all six Fan-in qualitative constructs, M2 only actual use, citations require exact JSON pointer/quote and ledger or scope; missing evidence not automatic false; same case key and opportunity definitions B/C','cycle_only_adaptation':'replace FI full-execution graph variant meaning with simple-cycle path signature; replace FI Q-id retention enum by frozen Cycle case-family opportunity IDs','opportunity_key_manifest_sha256':sha(K/'SHA256.json'),'source_fanin_contract_sha256':sha(F/'CONTRACT.json'),'source_fanin_review_schema_sha256':sha(F/'REVIEW_SCHEMA.json'),'source_fanin_system_prompt_sha256':sha(F/'SYSTEM_PROMPT.txt'),'schema_valid':True,'no_model_api_calls':True,'no_response_seen':True,'no_labels':True,'no_training':True}
(O/'CONTRACT.json').write_text(json.dumps(d,ensure_ascii=False,sort_keys=True,indent=2)+'\n');(O/'SHA256.json').write_text(json.dumps({p.name:sha(p) for p in O.iterdir() if p.is_file()},indent=2)+'\n');print(json.dumps(d,indent=2))
