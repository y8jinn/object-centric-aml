"""Preserve blinded v3 inputs; explicitly freeze standard API service tier."""
import hashlib,json
from pathlib import Path
import tiktoken
R=Path(__file__).resolve().parents[1];P=R/'outputs/amlworld_rich_integrated_review_packets_v3';C=R/'outputs/amlworld_rich_integrated_review_contract_v3';K=R/'outputs/amlworld_rich_integrated_review_custodian_v3';O=R/'outputs/amlworld_rich_integrated_review_packets_v4';D=R/'outputs/amlworld_rich_integrated_review_contract_v4';J=R/'outputs/amlworld_rich_integrated_review_custodian_v4'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def put(p,x):
 with p.open('x') as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
assert not any(x.exists() for x in (O,D,J))
for base in (P,C,K):
 for n,h in read(base/'SHA256.json').items():assert sha(base/n)==h,n
D.mkdir(mode=0o700);contract=read(C/'CONTRACT.json');contract['version']='integrated-review-v4';contract['service_tier']='default';contract['service_tier_reason']='explicit standard pricing; no change to investigative or reviewer content';contract['prior_contract_sha256']=sha(C/'CONTRACT.json');put(D/'CONTRACT.json',contract)
(D/'SYSTEM_PROMPT.txt').write_text((C/'SYSTEM_PROMPT.txt').read_text());put(D/'REVIEW_SCHEMA.json',read(C/'REVIEW_SCHEMA.json'));put(D/'SHA256.json',{p.name:sha(p) for p in D.iterdir() if p.is_file()})
O.mkdir(mode=0o700);(O/'requests').mkdir();enc=tiktoken.get_encoding('o200k_base');manifest=[]
for x in read(P/'REQUESTS.json'):
 old=read(P/'requests'/(x['review_id']+'.json'));assert 'service_tier' not in old;new=dict(old,service_tier='default');dest=O/'requests'/(x['review_id']+'.json');put(dest,new);estimate=len(enc.encode(json.dumps(new,ensure_ascii=False,sort_keys=True,separators=(',',':'))));assert estimate+16384+512<=114000
 manifest.append({'review_id':x['review_id'],'request_sha256':sha(dest),'previous_request_sha256':x['request_sha256'],'factual_reference_sha256':x['factual_reference_sha256'],'token_estimate':estimate})
assert len(manifest)==96;put(O/'REQUESTS.json',manifest);t=sum(x['token_estimate'] for x in manifest);put(O/'COST_PREFLIGHT.json',{'model':'gpt-6.1-sol','service_tier':'default','reasoning':'high','requests':96,'input_tokens_estimate':t,'input_max_estimate':max(x['token_estimate'] for x in manifest),'output_limit':16384,'typical_output_4000_usd':t*2/1e6+96*4000*10/1e6,'max_output_30m_cache_write_plus_pad_usd':(t+96*512)*2.5/1e6+96*16384*10/1e6,'cost_estimate_not_tokenizer_guarantee':True,'no_paid_calls':True});put(O/'SHA256.json',{str(p.relative_to(O)):sha(p) for p in O.rglob('*') if p.is_file()})
J.mkdir(mode=0o700);put(J/'REVIEW_KEY.json',read(K/'REVIEW_KEY.json'));(J/'REVIEW_KEY.json').chmod(0o600);put(J/'SHA256.json',{'REVIEW_KEY.json':sha(J/'REVIEW_KEY.json')})
print(json.dumps(read(O/'COST_PREFLIGHT.json'),indent=2))
