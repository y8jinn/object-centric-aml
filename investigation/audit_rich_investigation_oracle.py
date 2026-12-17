"""Independent ledger/trace reconstruction of prepared label-blind investigation cases."""
import hashlib,json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from runpy import run_path
import duckdb,networkx as nx,pandas as pd

R=Path(__file__).resolve().parents[1];B=R/'outputs/amlworld_rich_process_investigation_offline_v2';O=R/'outputs/amlworld_rich_process_investigation_independent_audit_v2';N=R/'outputs/amlworld_account_event_ocel_v1/full/transaction_edges.parquet';MASTER=R/'data/amlworld/HI-Small_accounts.csv'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
assert not O.exists()
for p,h in read(B/'SHA256.json').items():assert sha(B/p)==h,p
oracle=read(B/'evaluator_only/ORACLE.json');spec=read(B/'OUTPUT_SCHEMA.json');c=duckdb.connect();c.execute('SET threads=4');c.execute("SET memory_limit='4GB'")
roster=pd.read_parquet(R/'outputs/amlworld_rich_process_investigation_selection_v2/ROSTER_CUSTODIAN_ONLY.parquet');c.register('focus',roster[['account_id']]);c.execute("CREATE TEMP TABLE direct AS SELECT f.account_id,e.* FROM focus f JOIN read_parquet(?) e ON f.account_id=e.source OR f.account_id=e.target WHERE e.minute>=TIMESTAMP '2022-09-02' AND e.minute<TIMESTAMP '2022-09-18 16:19:00'",[str(N)]);direct=c.execute('SELECT account_id,txid FROM direct').df();assert not direct.duplicated(['account_id','txid']).any()
allowners=c.execute('SELECT CAST("Bank ID" AS BIGINT)::VARCHAR||\':\'||"Account Number" account_id,nullif(trim("Entity ID"),\'\') entity FROM read_csv(?,all_varchar=true)',[str(MASTER)]).df().set_index('account_id').entity.to_dict()
gmod=run_path(str(R/'src/exact_ocpm_structure.py'));graph=gmod['graph'];summary=[];errors=[];iso_checks=0
for path in sorted((B/'requests').glob('*/B.json')):
 case=path.parent.name;b=read(path);cr=read(path.parent/'C.json');bb=json.loads(b['input']);cc=json.loads(cr['input']);assert bb['common']==cc['common'] and b['instructions']==cr['instructions'] and b['text']==cr['text'];co=bb['common'];rr=cc['rich_process_evidence'];f=co['focal_account'];o=oracle[case];rows=co['transactions'];ledger={int(x['txid']):x for x in rows};assert len(ledger)==len(rows)
 own={x['account']:x['documented_entity'] for x in co['documented_owners']};assert all((None if allowners.get(k) is None or pd.isna(allowners.get(k)) else str(allowners[k]))==v for k,v in own.items())
 direct_ids=set(direct.loc[direct.account_id==f,'txid'].astype(int));local_direct={i for i,x in ledger.items() if (x['source']==f or x['target']==f) and '2022-09-02 00:00:00'<=x['minute']<'2022-09-18 16:19:00'};assert direct_ids==local_direct
 anchors=rr['executions'];statuses={int(z['anchor_txid']):z for z in rr['anchor_coverage_status']};anchors_by_id={int(z['anchor_txid']):z for z in anchors};assert len(anchors)==len(statuses)==len(anchors_by_id)
 allin={i for i in direct_ids if ledger[i]['target']==f and ledger[i]['source']!=f};assert allin==set(anchors_by_id)
 rebuilt=set();allpairs={}
 for w in anchors:
  anchor=ledger[int(w['anchor_txid'])];stamp=pd.Timestamp(anchor['minute']);sender=anchor['source'];events={int(i):ledger[int(i)] for i in w['physical_txids']};assert int(w['anchor_txid']) in events
  outs={i for i in direct_ids if ledger[i]['source']==f and ledger[i]['source']!=ledger[i]['target'] and 0<(pd.Timestamp(ledger[i]['minute'])-stamp).total_seconds()<=86400};assert outs==set(w['outbound_txids'])
  for i in outs:allpairs.setdefault(i,set()).add(int(w['anchor_txid']))
  if statuses[int(w['anchor_txid'])]['computation_limit_reason'] is not None:continue
  for actor in set((f,sender)):
   timeline=defaultdict(list)
   for txid,e in events.items():
    if e['source']==actor:timeline[e['minute']].append((txid,'Send'))
    if e['target']==actor:timeline[e['minute']].append((txid,'Receive'))
   for x,y in pairwise(sorted(timeline)):
    for (i,ir) in timeline[x]:
     for (j,jr) in timeline[y]:
      if i!=j:rebuilt.add((actor,i,j,ir,jr))
 stored={(x['object_account'],int(x['from_txid']),int(x['to_txid']),x['from_role'],x['to_role']) for x in rr['role_transition_witnesses']}
 if rebuilt!=stored:errors.append({'case':case,'type':'ROLE_TRANSITION_RECONSTRUCTION','missing':len(rebuilt-stored),'extra':len(stored-rebuilt)})
 validrs=[]
 for actor,i,j,ir,jr in rebuilt:
  x,y=ledger[i],ledger[j];lag=(pd.Timestamp(y['minute'])-pd.Timestamp(x['minute'])).total_seconds()/60
  if actor!=f and ir=='Receive' and jr=='Send' and y['target']==f and y['source']==actor and 0<lag<=1440:validrs.append((i,j))
 opairs={tuple(x) for x in o['objective_evidence']['Q1_sender_rs_tx_pairs']}
 if set(validrs)!=opairs:errors.append({'case':case,'type':'Q1_PAIRS','expected':len(validrs),'oracle':len(opairs)})
 shared={str(k):sorted(v) for k,v in allpairs.items() if len(v)>=2};assert shared==o['objective_evidence']['Q2_unique_shared_outbound_and_anchors']
 sender={ledger[i]['source'] for i in allin};og=defaultdict(list)
 for a in sender:
  if own.get(a):og[str(own[a])].append(a)
 merged={k:sorted(v) for k,v in og.items() if len(v)>1};assert merged=={k:sorted(v) for k,v in o['objective_evidence']['Q3_documented_owner_to_accounts'].items()}
 fx={i for i in direct_ids if ledger[i]['pcurrency']!=ledger[i]['rcurrency']};assert fx==set(o['objective_evidence']['Q6_direct_fx_txids'])
 for x in rr['repeated_structure_witnesses']:
  aa,bb=int(x['anchor_a']),int(x['anchor_b']);a1,a2=anchors_by_id[aa],anchors_by_id[bb];assert not set(a1['physical_txids'])&set(a2['physical_txids']);assert abs((pd.Timestamp(ledger[aa]['minute'])-pd.Timestamp(ledger[bb]['minute'])).total_seconds())>2880*60
  for ident in (aa,bb):assert all(statuses[ident][k] for k in ('prior_scope_complete','post_scope_complete','variant_resolved'))
  def make(w):
   ev={int(i):{'txid':int(i),'minute':ledger[int(i)]['minute'],'source':ledger[int(i)]['source'],'target':ledger[int(i)]['target']} for i in w['physical_txids']};roles={i:('anchor' if i==int(w['anchor_txid']) else 'focal_other_receipt') for i in ev};g=graph(ev,roles,f,own)
   for _,d in g.nodes(data=True):
    if d['family']=='T':d['color']='EVENT'
   return g
  g1,g2=make(a1),make(a2);assert nx.is_isomorphic(g1,g2,node_match=lambda x,y:x['color']==y['color'],edge_match=lambda x,y:x['relation']==y['relation']);iso_checks+=1
 v=o['verdicts'];assert (v['Q1']=='SUPPORTED')==bool(validrs);assert (v['Q2']=='SUPPORTED')==bool(shared);assert (v['Q3']=='SUPPORTED')==bool(merged);assert v['Q4']=='NOT_ESTABLISHED';assert (v['Q5']=='SUPPORTED')==bool(rr['repeated_structure_witnesses']);assert (v['Q6']=='SUPPORTED')==bool(fx)
 summary.append({'case':case,'raw_tx':len(rows),'direct_tx':len(direct_ids),'rebuilt_transitions':len(rebuilt),'stored_transitions':len(stored),'shared_outs':len(shared),'rs_candidates':len(validrs),'verified_repeats':len(rr['repeated_structure_witnesses'])})
assert len(summary)==48
O.mkdir();result={'cases':len(summary),'source_direct_ledger':'PASS','documented_ownership':'PASS','Q2_Q3_Q6_independent':'PASS','Q1_reconstructed_selected_transitions_errors':errors,'structural_recurrence_exact_isomorphism_checks':iso_checks,'recurrence_complete_scope_verified':True,'labels_read':False,'api_calls':0,'output_scope':'Q4 and investigation semantics are not ledger-crime labels; prior exposure census incomplete','cases_details':summary};(O/'AUDIT.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='cases_details'},indent=2))
