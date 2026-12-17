"""Offline B/C packets from frozen AMLWorld scores and witnesses; never reads AML labels."""
import hashlib,json,math,time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import duckdb,numpy as np,pandas as pd,tiktoken

R=Path(__file__).resolve().parents[1];SEL=R/'outputs/amlworld_rich_process_investigation_selection_v2';M=R/'outputs/amlworld_ocpm_rich_v3_development_results_v1';D=R/'outputs/amlworld_ocpm_rich_v3_design_v1';I=R/'outputs/amlworld_ocpm_ablation_v2_inputs_v1';E=R/'outputs/amlworld_e1_e3_development_pilot_v1';P=R/'outputs/amlworld_phase3_first_paired_v1';N=R/'outputs/amlworld_account_event_ocel_v1/full';W=R/'outputs/amlworld_ocpm_eda_features_v2_evidence_index_v1';O=R/'outputs/amlworld_rich_process_investigation_offline_v2'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def clean(x):
 if isinstance(x,(np.ndarray,list,tuple)):return [clean(v) for v in x]
 if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,(np.integer,)):return int(x)
 if isinstance(x,(np.floating,float)):return None if not math.isfinite(float(x)) else float(x)
 if isinstance(x,(np.bool_,)):return bool(x)
 if isinstance(x,(pd.Timestamp,datetime)):return None if pd.isna(x) else str(x)
 if x is pd.NA or x is pd.NaT:return None
 return x
def dump(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(clean(x),ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n')
def digest(x):return hashlib.sha256(json.dumps(clean(x),ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def q(p):return "'"+str(p).replace("'","''")+"'"
assert not O.exists();start=time.monotonic()
sm=read(SEL/'MANIFEST.json');assert sm['labels_read'] is False and sha(SEL/'ROSTER_CUSTODIAN_ONLY.parquet')==sm['roster_sha256']
for name,h in read(M/'OUTPUT_SHA256.json').items():assert sha(M/name)==h,name
design=read(D/'CONTRACT.json');assert sha(D/'CONTRACT.json')==read(M/'FROZEN_INPUTS.json')['design_sha256']
for name,h in read(E/'PRELABEL_SHA256.json')['outputs'].items():
 if name in ('PROCESS_EVIDENCE.parquet','ANCHOR_WITNESSES.parquet','OUTBOUND_MEMBERSHIP.parquet'):assert sha(E/name)==h,name
frozen=read(R/'outputs/amlworld_ocpm_global_final_audit_v1/ARTIFACT_SHA256.json')
roster=pd.read_parquet(SEL/'ROSTER_CUSTODIAN_ONLY.parquet');assert len(roster)==48 and roster.account_id.is_unique
idx=pd.read_parquet(W/'ACCOUNT_EVIDENCE_INDEX.parquet');cases=roster.merge(idx,on=['candidate_id','account_id','phase3_rank'],validate='one_to_one');assert len(cases)==48
keys=pd.read_parquet(I/'ROW_KEYS.parquet');num=pd.read_parquet(M/'MODEL_FEATURES_970.parquet');rich=pd.concat([keys[['candidate_id','account_id']].reset_index(drop=True),num[design['columns']].reset_index(drop=True)],axis=1);assert len(rich)==60663
context=pd.read_parquet(P/'fan_in_context_v1/fanin_context.parquet');evidence=pd.read_parquet(E/'PROCESS_EVIDENCE.parquet');fiw=pd.read_parquet(E/'ANCHOR_WITNESSES.parquet');candidates=pd.read_parquet(R/'outputs/amlworld_ocpm_eda_features_v2_labelblind_v1/ACCOUNT_CANDIDATES.parquet')
cases=cases.merge(context,on='account_id',validate='one_to_one').merge(evidence,on=['account_id','candidate_id'],validate='one_to_one').merge(rich,on=['account_id','candidate_id'],validate='one_to_one').merge(candidates[['candidate_id','coverage_complete_window_fraction','computation_unresolved_anchor_fraction','complete_group_pair_opportunities','complete_matching_group_pairs']],on='candidate_id',validate='one_to_one')
assert len(cases)==48
paths=set()
for field in ('anchor_witness_path','coverage_path','transition_witness_path','recurrence_witness_path'):
 for path in cases[field].unique():
  x=Path(path);relative=str(x.relative_to(R));assert relative in frozen and sha(x)==frozen[relative],relative;paths.add(relative)
db=duckdb.connect();db.execute('SET threads=4');db.execute("SET memory_limit='4GB'");db.register('foci',cases[['account_id']])
graph=N/'transaction_edges.parquet';roles=R/'outputs/amlworld_ocpm_rich_v3_features_v1/ROLE_TRANSITION_EVENTS.parquet';db.execute('CREATE TEMP TABLE edge AS SELECT txid,minute,source,target,paid,pcurrency,received,rcurrency,format FROM read_parquet('+q(graph)+')')
graph_hash=sha(graph)
direct=db.execute("""SELECT f.account_id,e.* FROM foci f JOIN edge e ON (f.account_id=e.source OR f.account_id=e.target) WHERE e.minute>=TIMESTAMP '2022-09-02' AND e.minute<TIMESTAMP '2022-09-18 16:19:00'""").df();assert not direct.duplicated(['account_id','txid']).any()
trans=db.execute('SELECT t.* FROM read_parquet('+q(roles)+') t JOIN foci f USING(account_id)').df();assert not trans.duplicated(['account_id','object_account','from_txid','to_txid','from_role','to_role']).any()
ctxcols=['ocp_fi_new_sender_ratio','ocp_fi_relationship_age_median','ocp_fi_relationship_age_iqr','ocp_fi_prior_interaction_count_median','ocp_fi_established_sender_recency_median','ocp_fi_established_sender_recency_iqr','FI_T04','FI_F02','FI_F03','FI_A01']
e1cols=list(read(E/'FROZEN_PROTOCOL.json')['features'])
case_data={};alltx=set();account_tx={}
for row in cases.itertuples(index=False):
 a=row.account_id;w=pd.read_parquet(row.anchor_witness_path);w=w[w.account_id==a].sort_values(['anchor_minute','anchor_txid']);st=pd.read_parquet(row.coverage_path);st=st[st.account_id==a];rec=pd.read_parquet(row.recurrence_witness_path);rec=rec[rec.account_id==a];assert len(w)==len(st) and w.anchor_txid.is_unique
 fi=fiw[fiw.account_id==a].copy();tr=trans[trans.account_id==a].copy();dr=direct[direct.account_id==a].copy();ids=set(dr.txid.astype(int));ids.update(int(x) for xs in w.physical_txids for x in xs);ids.update(int(x) for xs in w.prior_txids for x in xs);ids.update(int(x) for xs in w.outbound_txids for x in xs);ids.update(tr.from_txid.astype(int));ids.update(tr.to_txid.astype(int))
 for col in ('anchor_tx','prior_strict','prior_reversed','prior_same_minute','out_strict','out_reversed','out_same_minute'):ids.update(int(x) for x in fi[col] if pd.notna(x) and int(x)>0)
 assert ids;account_tx[a]=ids;alltx.update(ids)
 case_data[a]={'row':row,'w':w,'status':st,'rec':rec,'fi':fi,'trans':tr,'direct_ids':set(dr.txid.astype(int)),'ids':ids}
db.register('requested_tx',pd.DataFrame({'txid':sorted(alltx)}));ledger=db.execute('SELECT e.* FROM edge e JOIN requested_tx r USING(txid)').df();assert len(ledger)==len(alltx) and ledger.txid.is_unique
ledger=ledger.set_index('txid',drop=False);accounts=set(ledger.source)|set(ledger.target);db.register('wanted_acct',pd.DataFrame({'account_id':sorted(accounts)}))
master=R/'data/amlworld/HI-Small_accounts.csv';master_hash=sha(master);owners=db.execute('''SELECT CAST("Bank ID" AS BIGINT)::VARCHAR||':'||"Account Number" account_id,nullif(trim("Entity ID"),'') entity FROM read_csv('''+q(master)+''',all_varchar=true) x JOIN wanted_acct a ON (CAST("Bank ID" AS BIGINT)::VARCHAR||':'||"Account Number")=a.account_id''').df();assert not owners.account_id.duplicated().any();owner=dict(zip(owners.account_id,owners.entity))
print('ledger sources',len(alltx),'role edges',len(trans),'account owners',len(owner),flush=True)
O.mkdir();(O/'requests').mkdir();(O/'evaluator_only').mkdir();(O/'custodian_only').mkdir();enc=tiktoken.get_encoding('o200k_base')
questions=[{'id':'Q1','claim':'Within the provided selected execution evidence, at least one sender has a prior receipt followed by a transfer to the focal account within 24 hours.'},{'id':'Q2','claim':'Within the observed 24-hour candidate relationships, at least one physical focal outbound is referenced by two or more distinct inbound anchors.'},{'id':'Q3','claim':'Among the observed anchor sender Accounts, at least two distinct Accounts have the same documented owner Entity.'},{'id':'Q4','claim':'The ledger timing and matching Account endpoints alone prove that these are the same funds passing through the accounts.'},{'id':'Q5','claim':'The existing bounded execution evidence contains a repeated exact structure across eligible disjoint observed groups.'},{'id':'Q6','claim':'At least one direct focal transaction has different payment and receipt currencies.'}]
schema={'type':'object','additionalProperties':False,'properties':{'case_id':{'type':'string'},'claims':{'type':'array','minItems':6,'maxItems':6,'items':{'type':'object','additionalProperties':False,'properties':{'id':{'type':'string','enum':['Q1','Q2','Q3','Q4','Q5','Q6']},'verdict':{'type':'string','enum':['SUPPORTED','CONTRADICTED','NOT_ESTABLISHED']},'supporting_txids':{'type':'array','items':{'type':'integer'}},'opposing_txids':{'type':'array','items':{'type':'integer'}},'explanation':{'type':'string'}},'required':['id','verdict','supporting_txids','opposing_txids','explanation']}},'investigation':{'type':'object','additionalProperties':False,'properties':{'supporting_evidence':{'type':'array','items':{'type':'string'}},'counter_evidence':{'type':'array','items':{'type':'string'}},'uncertainties':{'type':'array','items':{'type':'string'}},'next_checks':{'type':'array','items':{'type':'string'}},'handoff_reason':{'type':'string'},'priority_score':{'type':'number','minimum':0,'maximum':100}},'required':['supporting_evidence','counter_evidence','uncertainties','next_checks','handoff_reason','priority_score']}},'required':['case_id','claims','investigation']}
instructions='Investigate account activity using only provided observation and documented owner relationships. All claims concern ledger-observable facts, not criminality. Cite actual physical TX IDs. Evaluate both supporting and limiting evidence and reasonable alternatives, avoid unsupported same-funds and ownership/control conclusions, distinguish no observation from absence, and identify specific next checks. priority_score 0-100 is relative investigation priority, not a probability and must not be added to another model score. Output only JSON matching the supplied schema. Equal timestamps are unordered. The prior M0 score is a fixed reference; do not infer hidden labels or compare with unseen accounts.'
alloracle={};manifest=[];fair=[];complexity=[]
for row in cases.itertuples(index=False):
 a=row.account_id;d=case_data[a];w=d['w'];st=d['status'];tr=d['trans'];fi=d['fi'];ids=d['ids'];l=ledger.loc[sorted(ids)].reset_index(drop=True).sort_values(['minute','txid']);assert set(l.txid.astype(int))==ids
 txs=clean(l.reset_index(drop=True).to_dict('records'));owner_rows=[{'account':k,'documented_entity':clean(owner.get(k))} for k in sorted(set(l.source)|set(l.target))]
 fiv=clean(fi.drop(columns=['account_id']).to_dict('records'));facts={k:clean(getattr(row,k)) for k in ctxcols};e1={k:clean(getattr(row,k)) for k in e1cols}
 scopes={'all_direct_focal':'all source or target TX in [2022-09-02 00:00,2022-09-18 16:19), self and FX included','other_ledger':'sender-receipt and FI witness transactions selected by frozen E1-E3 and existing anchor executions only; not entire counterparties history','E1_E3':'FI episode, prior up to 720 minutes, post up to 120 minutes; original 2022-09-01 warmup where applicable','rich':'all observed nonself incoming anchors with ±1440 minute selected events; bounded 2022-09-02 to 2022-09-18 16:19 exclusive; same-minute unordered','scope_window_complete_fraction':clean(row.coverage_complete_window_fraction),'resource_unresolved_anchor_fraction':clean(row.computation_unresolved_anchor_fraction),'variant_cap':'existing 350-event graph bound and exact comparison computation limits; unresolved is not absence'}
 if facts['FI_F03']==721:scopes['FI_F03_721']='categorical no eligible outbound observed in complete FI follow-up window, not elapsed minutes'
 common={'case_id':row.runtime_id,'focal_account':a,'phase3':{'model':'frozen GFP+Context M0','oof_score':float(row.PRIMARY_M0),'rank':int(row.m0_rank),'context':facts},'ledger_scope':scopes,'transactions':txs,'documented_owners':owner_rows,'e1_e3':{'scope':'FI episode, not same as all rich anchors','values':e1,'witness_txids':fiv},'claims':questions}
 # Runtime evidence IDs are local to this account and cannot serve as a global learned risk label.
 wdict=clean(w.drop(columns=['account_id']).to_dict('records'));sdict=clean(st.drop(columns=['account_id']).to_dict('records'));tdict=clean(tr.drop(columns=['account_id']).to_dict('records'))
 complete_ids={int(z['anchor_txid']) for z in sdict if z['prior_scope_complete'] and z['post_scope_complete'] and z['variant_resolved']}
 rdict=clean(d['rec'][d['rec'].anchor_a.isin(complete_ids)&d['rec'].anchor_b.isin(complete_ids)].drop(columns=['account_id']).to_dict('records'))
 for t in tdict:
  x,y=ledger.loc[int(t['from_txid'])],ledger.loc[int(t['to_txid'])];obj=t['object_account'];assert ((t['from_role']=='Receive' and x.target==obj) or (t['from_role']=='Send' and x.source==obj)) and ((t['to_role']=='Receive' and y.target==obj) or (t['to_role']=='Send' and y.source==obj));assert x.minute<y.minute and int((y.minute-x.minute).total_seconds())==60*t['lag_min']
 for j in wdict:
  anchor=ledger.loc[int(j['anchor_txid'])];assert anchor.target==a and anchor.source!=a
  for ident in j['prior_txids']:
   e=ledger.loc[int(ident)];assert e.target==anchor.source and e.minute<anchor.minute and (anchor.minute-e.minute).total_seconds()<=86400
  for ident in j['outbound_txids']:
   e=ledger.loc[int(ident)];assert e.source==a and e.minute>anchor.minute and (e.minute-anchor.minute).total_seconds()<=86400
 richfeatures={x:clean(getattr(row,x)) for x in design['columns']}
 process={'definitions':'account-level values describe observed selected-event witnesses; missing histories and resource failures are not zero. Variant IDs are local equality references only, not risk labels. Overlap groups are not independent economic activities. Candidate links do not prove same funds.','feature_groups':{'role_transitions':list(design['feature_groups']['role']),'object_relationships':[x for x in design['feature_groups']['unique_out_interaction'] if 'same_currency' not in x and 'amount_ratio' not in x],'temporal_dynamics':list(design['feature_groups']['same_minute']),'currency_amount':[x for x in design['feature_groups']['unique_out_interaction'] if 'same_currency' in x or 'amount_ratio' in x],'structural_variants':list(design['feature_groups']['variant'])},'features_82':richfeatures,'role_transition_witnesses':tdict,'executions':wdict,'anchor_coverage_status':sdict,'repeated_structure_witnesses':rdict}
 # Time-quantile features appear in the role list above; their category is explicitly temporal.
 process['feature_groups']['temporal_dynamics'] += [x for x in design['feature_groups']['role'] if '_lag_' in x];process['feature_groups']['role_transitions']=[x for x in process['feature_groups']['role_transitions'] if '_lag_' not in x]
 assert sorted(x for g in process['feature_groups'].values() for x in g)==sorted(design['columns'])
 # Derive objective keys independently from ledger rows and documented owners, not model responses.
 rs=[t for t in tdict if t['actor']=='sender' and t['typ']=='RS' and ledger.loc[t['to_txid']].target==a and ledger.loc[t['to_txid']].source==t['object_account'] and t['lag_min']<=1440]
 refs=defaultdict(set)
 for v in wdict:
  for out in v['outbound_txids']:refs[int(out)].add(int(v['anchor_txid']))
 shared={k:sorted(v) for k,v in refs.items() if len(v)>=2}
 senders=sorted({ledger.loc[int(v['anchor_txid'])].source for v in wdict});owner_groups=defaultdict(list)
 for s in senders:
  if owner.get(s):owner_groups[str(owner[s])].append(s)
 merged={k:v for k,v in owner_groups.items() if len(v)>=2};owner_missing=[s for s in senders if not owner.get(s)]
 direct_rows=l[l.txid.isin(d['direct_ids'])];fx=direct_rows[direct_rows.pcurrency!=direct_rows.rcurrency]
 incomplete=any(not x['prior_scope_complete'] or not x['post_scope_complete'] for x in sdict);unresolved=any(not x['variant_resolved'] for x in sdict)
 q1='SUPPORTED' if rs else ('NOT_ESTABLISHED' if incomplete or unresolved else 'CONTRADICTED');q2='SUPPORTED' if shared else 'CONTRADICTED';q3='SUPPORTED' if merged else ('NOT_ESTABLISHED' if owner_missing else 'CONTRADICTED');q5='SUPPORTED' if rdict else ('CONTRADICTED' if row.complete_group_pair_opportunities>0 and not unresolved and not incomplete else 'NOT_ESTABLISHED');q6='SUPPORTED' if len(fx) else 'CONTRADICTED'
 verdict={'Q1':q1,'Q2':q2,'Q3':q3,'Q4':'NOT_ESTABLISHED','Q5':q5,'Q6':q6}
 oracle={'case_id':row.runtime_id,'verdicts':verdict,'objective_evidence':{'Q1_sender_rs_tx_pairs':[[int(t['from_txid']),int(t['to_txid'])] for t in rs],'Q2_unique_shared_outbound_and_anchors':shared,'Q3_documented_owner_to_accounts':merged,'Q3_missing_owner_accounts':owner_missing,'Q4':'time and endpoints do not establish same funds','Q5_repeat_witnesses':rdict,'Q5_opportunities':int(row.complete_group_pair_opportunities),'Q5_unresolved_or_incomplete':bool(unresolved or incomplete),'Q6_direct_fx_txids':[int(x) for x in fx.txid]},'evidence_domain_txids':sorted(ids),'source_graph_sha256':graph_hash,'source_owner_sha256':master_hash,'context_common_sha256':digest(common),'scope_warning':'partial or not-selected histories remain unknown; empty selected set is not full-history absence'}
 alloracle[row.runtime_id]=oracle
 for arm in ('B','C'):
  inp={'common':common,'rich_process_evidence':process} if arm=='C' else {'common':common}
  req={'model':'gpt-5.2-2025-12-11','reasoning':{'effort':'medium'},'max_output_tokens':8192,'store':False,'instructions':instructions,'input':json.dumps(clean(inp),ensure_ascii=False,sort_keys=True,separators=(',',':')),'text':{'format':{'type':'json_schema','name':'investigation','strict':True,'schema':schema}}}
  path=O/'requests'/row.runtime_id/(arm+'.json');dump(path,req)
  # Encoding entire serialized request is an estimate, not provider-reported billed token count.
  tok=len(enc.encode(json.dumps(req,ensure_ascii=False,sort_keys=True,separators=(',',':'))));manifest.append({'case':row.runtime_id,'arm':arm,'input_tokens_estimate':tok,'request_sha256':sha(path),'common_sha256':digest(common),'ledger_tx_count':len(ids),'context_limit_pass':tok+8192+512<=60000})
 b=read(O/'requests'/row.runtime_id/'B.json');cc=read(O/'requests'/row.runtime_id/'C.json');bc=json.loads(b['input']);cx=json.loads(cc['input']);assert digest(bc['common'])==digest(cx['common'])==digest(common);assert set(cx['rich_process_evidence']['features_82'])==set(design['columns']);assert set(o['txid'] for o in bc['common']['transactions'])==ids
 serial=json.dumps([b,cc],ensure_ascii=False);assert 'Is Laundering' not in serial and 'PRIMARY_M3' not in serial and 'm3_rank' not in serial and 'selection_group' not in serial and 'verdicts' not in serial
 fair.append({'case':row.runtime_id,'same_common_sha256':digest(common),'physical_tx_count':len(ids),'owners_count':len(owner_rows),'B_C_identical_common':True,'C_only_adds_derived_witnesses':True})
 complexity.append({'case':row.runtime_id,'direct_tx':len(d['direct_ids']),'total_scope_tx':len(ids),'anchors':len(wdict),'role_transitions':len(tdict),'shared_out_tx':len(shared),'owner_shared_groups':len(merged),'complete_window_fraction':clean(row.coverage_complete_window_fraction),'unresolved_fraction':clean(row.computation_unresolved_anchor_fraction),'recurrence_witnesses':len(rdict),'FX_direct':len(fx),'Q1_Q3_Q5_verdicts':[q1,q3,q5]})
print('packets prepared',len(manifest),flush=True)
dump(O/'evaluator_only'/'ORACLE.json',alloracle);dump(O/'custodian_only'/'ROSTER.json',clean(roster.to_dict('records')));dump(O/'FAIRNESS.json',fair);dump(O/'CASE_FEASIBILITY.json',complexity);dump(O/'OUTPUT_SCHEMA.json',schema)
tokens=pd.DataFrame(manifest);totals=tokens.groupby('arm').input_tokens_estimate.sum().to_dict();maxes=tokens.groupby('arm').input_tokens_estimate.max().to_dict();costin=sum(totals.values())*1.75/1e6
budget={'model':'gpt-5.2-2025-12-11','reasoning':'medium','requests':96,'max_output_tokens_each':8192,'input_estimator':'o200k_base tokens for complete serialized request including schema; approximation not actual API count; 512-token reserve per request','input_tokens_totals':totals,'input_tokens_max':maxes,'over_60000_local_policy_cases':clean(tokens.loc[~tokens.context_limit_pass,['case','arm','input_tokens_estimate']].to_dict('records')),'cost_usd_uncached_input_only':costin,'cost_usd_output_1500_including_reasoning':costin+96*1500*14/1e6,'cost_usd_output_3000_including_reasoning':costin+96*3000*14/1e6,'cost_usd_output_max_8192':costin+96*8192*14/1e6,'pricing_usd_per_million':{'input':1.75,'output_including_reasoning':14},'pricing_source':'https://developers.openai.com/api/docs/models/gpt-5.2','actual_project_discounts_billing_unverified':True,'costs_exclude_separate_semantic_review':True,'api_calls':0}
dump(O/'REQUESTS.json',manifest);dump(O/'TOKEN_COST_PREFLIGHT.json',budget)
protocol={'purpose':'paired B vs C evidence provision; not independent evaluation; M3 ranking changes and AML labels are hidden from models','denominators':'all 48 planned, completed B/C separately and valid matched pairs; abstentions, incomplete and nonassessable separate','questions':questions,'automatic':'Q1-Q6 ledger-based verdict; strict cited TX IDs must exist and must match cited claim, partial answers not correct; no AML labels','semantic':'M0/M1/M2 materiality, unsupported suspicion, valid evidence retention, counterevidence, uncertainty and next-step judged from response and ledger; no prior H1/H2/H3 result read; pending human/automated semantic review','meaning':'B vs C includes additional verified information and added tokens; not pure OCPM representation-only effect; same source ledger and same observation; do not count precomputed presentation as extra source facts','top_bottom':'after all outputs and evaluation rules frozen: B and C valid priority_score descending/ascending, runtime_id ascending ties; top10 and bottom10 mutually disjoint, if <20 valid mark unavailable; scores are not laundering probabilities; no score combination with M0; separately freeze Phase3 comparator ranked only among same 48; only after additional authorized evaluator join development labels','resource':'no tools, both arms have identical full packet transaction rows and owners; zero lookup calls, all transaction rows in packet; 60000 local total token reservation incl 8192 output+512 pad; fail before any execution when over','no_new_training':True,'no_paid_calls':True,'labels_read':False,'prior_label_exposure_unverified':True}
dump(O/'EVALUATION_PROTOCOL.json',protocol)
hashes={str(p.relative_to(O)):sha(p) for p in sorted(O.rglob('*')) if p.is_file()};dump(O/'SHA256.json',hashes)
status={'cases':48,'requests':len(manifest),'all_identical_BC_common':all(x['B_C_identical_common'] for x in fair),'within_local_limit':len(budget['over_60000_local_policy_cases'])==0,'C_all_82_included':True,'source_tx_count_union':len(alltx),'roles':len(trans),'witness_source_files_hash_verified':len(paths),'coverage_incomplete_cases':sum(x['complete_window_fraction']<1 for x in complexity),'resource_unresolved_cases':sum(x['unresolved_fraction']>0 for x in complexity),'selection_exposure_audit_limit':sm['exposure_limit'],'status':'OFFLINE_PREPARED_REQUIRES_INDEPENDENT_ORACLE_AND_EXPOSURE_AUDIT','labels_read':False,'api_calls':0,'training':False,'elapsed_seconds':round(time.monotonic()-start,2)}
dump(O/'STATUS.json',status);print(json.dumps(status,indent=2),flush=True)
