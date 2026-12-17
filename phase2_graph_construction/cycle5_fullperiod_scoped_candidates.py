#!/usr/bin/env python3
"""Label-free additional five-cycles in full HI-Small small SCCs only.

This is a separate scope feasibility study, never merged with frozen Phase3
target-window candidates. SCCs >12 are explicitly unenumerated.
"""
import hashlib,json,time
from pathlib import Path
import duckdb,networkx as nx,numpy as np,pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
R=Path(__file__).resolve().parents[1];G=R/'outputs/amlworld_account_event_ocel_v1/full/transaction_edges.parquet';O=R/'outputs/amlworld_cycle5_fullperiod_scoped_candidates_v1';TARGET=R/'outputs/amlworld_cycle5_phase3_candidates_v1'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def canon(route):
 t=tuple(route);return min(t[i:]+t[:i] for i in range(5))
def main():
 assert not O.exists();t=time.monotonic();db=duckdb.connect();db.execute('SET threads=4');db.execute("SET memory_limit='3GB'")
 pairs=db.execute("SELECT source,target,bool_or(minute>=TIMESTAMP '2022-09-02') AS in_target FROM read_parquet(?) WHERE minute>=TIMESTAMP '2022-09-01' AND minute<TIMESTAMP '2022-09-18 16:19' AND source<>target GROUP BY source,target ORDER BY source,target",[str(G)]).df();v,labels=pd.factorize(pd.concat([pairs.source,pairs.target],ignore_index=True),sort=True);n=len(pairs);s=v[:n];d=v[n:];sp=csr_matrix((np.ones(n,dtype=np.uint8),(s,d)),shape=(len(labels),len(labels)));ncomp,comp=connected_components(sp,directed=True,connection='strong');sizes=np.bincount(comp,minlength=ncomp);large=sizes>12;eligible=(sizes>=5)&(sizes<=12);mask=(comp[s]==comp[d])&eligible[comp[s]];parts=pd.DataFrame({'s':s[mask],'d':d[mask],'comp':comp[s[mask]]})
 routes=set()
 for key,group in parts.groupby('comp'):
  graph=nx.DiGraph();graph.add_edges_from(group[['s','d']].itertuples(index=False,name=None))
  for cycle in nx.simple_cycles(graph,length_bound=5):
   if len(cycle)==5:routes.add(canon(tuple(str(labels[i]) for i in cycle)))
 routes=sorted(routes);targetset={(a,b) for a,b,tgt in pairs.itertuples(index=False,name=None) if tgt};rows=[];edges=[];members=[]
 for i,route in enumerate(routes,1):
  rid=f'FULL5-{i:06d}';ok=all((route[j],route[(j+1)%5]) in targetset for j in range(5));rows.append({'route_id':rid,'route':list(route),'all_five_edges_in_phase3_target':ok});members.extend({'route_id':rid,'account_id':x} for x in route);edges.extend({'route_id':rid,'source':route[j],'target':route[(j+1)%5]} for j in range(5))
 rows=pd.DataFrame(rows);members=pd.DataFrame(members);edges=pd.DataFrame(edges); assert len(rows)==23 and len(members)==115
 targets={canon(tuple(x)) for x in pd.read_parquet(TARGET/'ROUTES.parquet').route};assert sum(tuple(x) in targets for x in rows.route)==int(rows.all_five_edges_in_phase3_target.sum())
 O.mkdir(mode=0o700);rows.to_parquet(O/'ROUTES.parquet',index=False);members.to_parquet(O/'MEMBERS.parquet',index=False);edges.to_parquet(O/'EDGES.parquet',index=False)
 contract={'scope':'full original period [2022-09-01,2022-09-18 16:19), structural five-cycles in SCC size 5..12','excluded':'all SCCs >12, including giant; unresolved not zero','labels_used':False,'separate_from_target_phase3_cohort':True,'do_not_merge_without_new_protocol':True,'source_graph_sha256':sha(G)};(O/'CONTRACT.json').write_text(json.dumps(contract,indent=2)+'\n')
 stats={'status':'LABEL_FREE_SCOPED_CANDIDATES_FROZEN','routes':len(rows),'unique_accounts':int(members.account_id.nunique()),'routes_fully_in_phase3_target':int(rows.all_five_edges_in_phase3_target.sum()),'routes_requiring_sep1_edges':int((~rows.all_five_edges_in_phase3_target).sum()),'scc_gt12_count':int(large.sum()),'largest_scc_accounts':int(sizes.max()),'giant_or_other_scc_gt12_not_enumerated':True,'elapsed_seconds':round(time.monotonic()-t,2),'api_calls':0};(O/'SUMMARY.json').write_text(json.dumps(stats,indent=2)+'\n');(O/'SHA256.json').write_text(json.dumps({x.name:sha(x) for x in sorted(O.iterdir()) if x.is_file()},indent=2)+'\n');print(json.dumps(stats,indent=2))
if __name__=='__main__':main()
