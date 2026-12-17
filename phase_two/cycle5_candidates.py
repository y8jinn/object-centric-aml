#!/usr/bin/env python3
"""Label-blind exact directed 5-cycle candidates in the Phase 3 target window."""
import hashlib,json,time,resource
from collections import Counter
from pathlib import Path
import duckdb,networkx as nx,numpy as np,pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
R=Path(__file__).resolve().parents[1]
GRAPH=R/'outputs/amlworld_account_event_ocel_v1/full/transaction_edges.parquet'
OLD=R/'outputs/amlworld_phase3_first_paired_v1/cycle_routes.parquet'
OUT=R/'outputs/amlworld_cycle5_phase3_candidates_v1'
START='2022-09-02 00:00:00';END='2022-09-18 16:19:00'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def canonical(route):
 t=tuple(route);return min(t[i:]+t[:i] for i in range(5))
def main():
 assert not OUT.exists();OUT.mkdir(mode=0o700);t=time.monotonic();gfp=R/'outputs/amlworld_gfp_account_safe_v1/account_gfp.parquet'
 source={'graph':sha(GRAPH),'old_routes':sha(OLD),'gfp':sha(gfp),'script':sha(Path(__file__))}
 contract={'population':'all simple directed cycles of exactly five distinct Account nodes in target-window graph','canonicalization':'rotation only; reverse is distinct if present','candidate':'all incident accounts, account-level features','start_inclusive':START,'end_exclusive':END,'scc_scope':'all SCCs, no size exclusion','self_edges':'excluded','labels_in_candidate_generation':False,'label_truth_later':'any positive TX on any incident cycle route directed edge within target window','existing_phase3_gfp':'reuse frozen 860 account aggregates, no recomputation','sim_step_mapping':'one simulated step represented as one UTC-unspecified source calendar day; inherited adapter assumption, not physical AMLSim equivalence','history_steps':20,'selection':'all routes, no label or output-informed choice'}
 (OUT/'CONTRACT.json').write_text(json.dumps(contract,indent=2)+'\n');(OUT/'SOURCE_SHA256.json').write_text(json.dumps(source,indent=2)+'\n')
 db=duckdb.connect();db.execute("SET memory_limit='3GB'");db.execute('SET threads=4')
 df=db.execute("SELECT DISTINCT source,target FROM read_parquet(?) WHERE minute>=?::TIMESTAMP AND minute<?::TIMESTAMP AND source<>target ORDER BY source,target",[str(GRAPH),START,END]).df()
 print('DISTINCT_PAIRS',len(df),'elapsed',round(time.monotonic()-t,1),flush=True)
 ids,labels=pd.factorize(pd.concat([df.source,df.target],ignore_index=True),sort=True);n=len(df);s=ids[:n];d=ids[n:]
 graph=csr_matrix((np.ones(n,dtype=np.uint8),(s,d)),shape=(len(labels),len(labels)))
 count,comp=connected_components(graph,directed=True,connection='strong');sizes=np.bincount(comp,minlength=count);selected=set(np.flatnonzero(sizes>=5));mask=(comp[s]==comp[d])&np.isin(comp[s],list(selected));segments=pd.DataFrame({'s':s[mask],'d':d[mask],'component':comp[s[mask]]})
 print('ACCOUNTS',len(labels),'SCC_AT_LEAST_5',len(selected),'MAX_SCC',int(sizes.max()),'SCC_EDGES',len(segments),'elapsed',round(time.monotonic()-t,1),flush=True)
 routes=set(); comp_results=[]
 for component,part in segments.groupby('component',sort=True):
  node_ids=np.flatnonzero(comp==component);net=nx.DiGraph();net.add_nodes_from(node_ids.tolist());net.add_edges_from(part[['s','d']].itertuples(index=False,name=None));found=set()
  for route in nx.simple_cycles(net,length_bound=5):
   if len(route)==5:found.add(canonical(tuple(str(labels[i]) for i in route)))
  routes.update(found);comp_results.append({'scc_size':len(node_ids),'edges':len(part),'five_cycles':len(found)})
  print('SCC',len(node_ids),'routes',len(found),'elapsed',round(time.monotonic()-t,1),flush=True)
 routes=sorted(routes);old={canonical(tuple(x)) for x in pd.read_parquet(OLD)['route']}; assert old<=set(routes),'previous small-SCC routes missing'
 rr=[{'route_id':f'CY5R-{i:08d}','route':list(route)} for i,route in enumerate(routes,1)]
 edges=pd.DataFrame([{'route_id':x['route_id'],'source':x['route'][i],'target':x['route'][(i+1)%5],'edge_index':i} for x in rr for i in range(5)],columns=['route_id','source','target','edge_index'])
 member=pd.DataFrame([{'route_id':x['route_id'],'account_id':a} for x in rr for a in x['route']],columns=['route_id','account_id'])
 candidates=member.groupby('account_id',as_index=False).size().rename(columns={'size':'incident_routes'}) if len(member) else pd.DataFrame(columns=['account_id','incident_routes'])
 assert not candidates.account_id.duplicated().any();assert len(member)==5*len(rr)
 missing=db.execute('SELECT count(*) FROM candidates c LEFT JOIN read_parquet(?) g USING(account_id) WHERE g.account_id IS NULL',[str(gfp)]).fetchone()[0];assert missing==0
 pd.DataFrame(rr,columns=['route_id','route']).to_parquet(OUT/'ROUTES.parquet',index=False);edges.to_parquet(OUT/'ROUTE_EDGES.parquet',index=False);member.to_parquet(OUT/'ROUTE_MEMBERS.parquet',index=False);candidates.to_parquet(OUT/'CANDIDATES.parquet',index=False)
 result={'status':'COMPLETE_LABEL_BLIND','target_directed_pairs':len(df),'scc_nontrivial_histogram':dict(Counter(int(x) for x in sizes if x>1)),'sccs_enumerated':comp_results,'routes':len(rr),'candidate_accounts':len(candidates),'old_routes_found':len(old),'gfp_missing':int(missing),'maxrss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'seconds':round(time.monotonic()-t,2),'aml_labels_accessed':False,'patterns_accessed':False,'api_calls':0}
 (OUT/'SUMMARY.json').write_text(json.dumps(result,indent=2)+'\n');files=[x for x in OUT.iterdir() if x.is_file()];(OUT/'SHA256.json').write_text(json.dumps({x.name:sha(x) for x in sorted(files)},indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
