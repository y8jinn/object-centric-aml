"""Independently verify blinded source facts against AMLWorld transaction and owner data."""
import hashlib,json
from pathlib import Path
from datetime import datetime
from collections import Counter
from runpy import run_path
import duckdb,pandas as pd,networkx as nx
R=Path(__file__).resolve().parents[1];P=R/'outputs/amlworld_rich_integrated_review_packets_v3';O=R/'outputs/amlworld_rich_integrated_review_source_validation_v1';G=R/'outputs/amlworld_account_event_ocel_v1/full/transaction_edges.parquet';M=R/'data/amlworld/HI-Small_accounts.csv'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def table(t):return [dict(zip(t['columns'],x)) for x in t['rows']]
assert not O.exists()
for n,h in read(P/'SHA256.json').items():assert sha(P/n)==h,n
refs={};alltx={};owners={};sig=set()
for row in read(P/'REQUESTS.json'):
 q=read(P/'requests'/(row['review_id']+'.json'));p=json.loads(q['input']);co=p['shared_ledger_and_context'];orac=p['ledger_only_oracle'];ref=p['verified_process_reference'];account=co['focal_account'];sig.add((orac['source_graph_sha256'],orac['source_owner_sha256']))
 rec={'common':co,'oracle':orac,'reference':ref};s=json.dumps({'context':co,'oracle':orac,'process':ref},sort_keys=True,ensure_ascii=False,separators=(',',':'));h=hashlib.sha256(s.encode()).hexdigest();assert h==row['factual_reference_sha256'];refs.setdefault(account,(h,rec));assert refs[account][0]==h
 for x in table(co['transactions']):
  i=int(x['txid']);alltx.setdefault(i,x);assert alltx[i]==x
 for x in table(co['documented_owners']):
  a=x['account'];owners.setdefault(a,x['documented_entity']);assert owners[a]==x['documented_entity']
assert len(refs)==48 and len(sig)==1 and next(iter(sig))==(sha(G),sha(M))
con=duckdb.connect();con.execute("SET memory_limit='4GB'");con.execute('SET threads=4');con.register('wanted',pd.DataFrame({'txid':sorted(alltx)}));raw=con.execute('SELECT e.txid,e.minute,e.source,e.target,e.paid,e.received,e.pcurrency,e.rcurrency,e.format FROM read_parquet(?) e JOIN wanted USING(txid)',[str(G)]).df();assert len(raw)==len(alltx) and raw.txid.is_unique
mismatches=[]
for x in raw.itertuples(index=False):
 a=alltx[int(x.txid)];b=x._asdict()
 if any(str(a[k])!=str(b[k]) for k in ('minute','source','target','pcurrency','rcurrency','format')) or any(abs(float(a[k])-float(b[k]))>1e-7 for k in ('paid','received')):mismatches.append(int(x.txid))
con.register('owners',pd.DataFrame([{'account':k,'owner':v} for k,v in owners.items()]));actual=con.execute('''SELECT o.account,o.owner,nullif(trim(s."Entity ID"),'') actual FROM owners o LEFT JOIN read_csv(?,all_varchar=true) s ON CAST(s."Bank ID" AS BIGINT)::VARCHAR||':'||s."Account Number"=o.account''',[str(M)]).df();assert len(actual)==len(owners);ownerbad=actual[actual.owner.fillna('')!=actual.actual.fillna('')].account.tolist()
con.register('focus',pd.DataFrame({'account':list(refs)}));direct=con.execute('''SELECT f.account,e.txid FROM focus f JOIN read_parquet(?) e ON (e.source=f.account OR e.target=f.account) WHERE e.minute>=TIMESTAMP '2022-09-02 00:00:00' AND e.minute<TIMESTAMP '2022-09-18 16:19:00' ''',[str(G)]).df();assert not direct.duplicated(['account','txid']).any();directby={k:set(v.txid.astype(int)) for k,v in direct.groupby('account')}
issues=[];counts=Counter();graph=run_path(str(R/'src/exact_ocpm_structure.py'))['graph']
for account,(_,rec) in refs.items():
 co=rec['common'];ref=rec['reference'];orac=rec['oracle'];events={int(x['txid']):x for x in table(co['transactions'])};directs={i for i,x in events.items() if (x['source']==account or x['target']==account) and '2022-09-02 00:00:00'<=x['minute']<'2022-09-18 16:19:00'}
 if directs!=directby.get(account,set()):issues.append({'focal_account':account,'type':'DIRECT_SCOPE_MISMATCH'})
 own={x['account']:x['documented_entity'] for x in table(co['documented_owners'])};executions={int(x['anchor_txid']):x for x in table(ref['executions'])};coverage={int(x['anchor_txid']):x for x in table(ref['anchor_coverage_status'])};assert set(executions)==set(coverage)
 for aid,x in executions.items():
  t=events[aid];assert t['target']==account and t['source']!=account;sender=t['source'];stamp=datetime.fromisoformat(t['minute']);assert set(x['physical_txids'])<=set(events)
  for i in x['prior_txids']:
   z=events[i];delta=(stamp-datetime.fromisoformat(z['minute'])).total_seconds();assert z['target']==sender and 0<delta<=86400
  for i in x['outbound_txids']:
   z=events[i];delta=(datetime.fromisoformat(z['minute'])-stamp).total_seconds();assert z['source']==account and z['target']!=account and 0<delta<=86400
  counts['executions']+=1
 for w in table(ref['role_transition_witnesses']):
  x,y=events[int(w['from_txid'])],events[int(w['to_txid'])];actor=w['object_account'];src=lambda z,role:z['source'] if role=='Send' else z['target'];assert src(x,w['from_role'])==actor and src(y,w['to_role'])==actor;delta=(datetime.fromisoformat(y['minute'])-datetime.fromisoformat(x['minute'])).total_seconds();assert delta>0 and delta==60*float(w['lag_min']);counts['role_transitions']+=1
 for w in table(ref['repeated_structure_witnesses']):
  a,b=executions[int(w['anchor_a'])],executions[int(w['anchor_b'])];aa=set(a['physical_txids']);bb=set(b['physical_txids']);assert not aa&bb and a['overlap_group']!=b['overlap_group'];assert all(coverage[int(z['anchor_txid'])]['prior_scope_complete'] and coverage[int(z['anchor_txid'])]['post_scope_complete'] and coverage[int(z['anchor_txid'])]['variant_resolved'] for z in (a,b));assert abs((datetime.fromisoformat(a['anchor_minute'])-datetime.fromisoformat(b['anchor_minute'])).total_seconds())>48*3600
  def mk(ex):
   ev={int(i):{'txid':int(i),'minute':events[int(i)]['minute'],'source':events[int(i)]['source'],'target':events[int(i)]['target']} for i in ex['physical_txids']};roles={i:('anchor' if i==int(ex['anchor_txid']) else 'focal_other_receipt') for i in ev};g=graph(ev,roles,account,own)
   for _,d in g.nodes(data=True):
    if d['family']=='T':d['color']='EVENT'
   return g
  assert nx.is_isomorphic(mk(a),mk(b),node_match=lambda x,y:x['color']==y['color'],edge_match=lambda x,y:x['relation']==y['relation']);counts['exact_variant_pairs']+=1
O.mkdir(mode=0o700);result={'status':'PASS' if not(mismatches or ownerbad or issues) else 'FAIL','independent_source':'HI-Small OCEL transaction_edges, accounts CSV; no transaction laundering labels','48_accounts':len(refs),'blinded_requests':96,'source_transaction_fields_checked':len(alltx),'documented_owner_accounts_checked':len(owners),'ledger_direct_scope_accounts_checked':48,'counts':dict(counts),'transaction_mismatches':mismatches,'owner_mismatches':ownerbad,'scope_mismatches':issues,'graph_sha256':sha(G),'owners_sha256':sha(M),'note':'candidate temporal links are not proof of same funds; selected-event role transitions do not prove full-ledger adjacency; validates sources, not LLM interpretations','no_aml_labels':True,'no_api':True};(O/'SOURCE_VALIDATION.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');(O/'SHA256.json').write_text(json.dumps({'SOURCE_VALIDATION.json':sha(O/'SOURCE_VALIDATION.json')},indent=2)+'\n');print(json.dumps(result,indent=2))
