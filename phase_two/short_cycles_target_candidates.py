#!/usr/bin/env python3
"""Label-blind exact 2/3-hop cycles for separate HI-Small feasibility only."""
import hashlib,json,time
from pathlib import Path
import duckdb,networkx as nx,numpy as np,pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
R=Path(__file__).resolve().parents[1];G=R/'outputs/amlworld_account_event_ocel_v1/full/transaction_edges.parquet';O=R/'outputs/amlworld_shortcycles_target_candidates_v1'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def canon(route):
 t=tuple(route);return min(t[i:]+t[:i] for i in range(len(t)))
def main():
 assert not O.exists();t=time.monotonic();db=duckdb.connect();db.execute("SET memory_limit='3GB'");db.execute('SET threads=4');df=db.execute("SELECT DISTINCT source,target FROM read_parquet(?) WHERE minute>=TIMESTAMP '2022-09-02' AND minute<TIMESTAMP '2022-09-18 16:19' AND source<>target ORDER BY source,target",[str(G)]).df();ids,labels=pd.factorize(pd.concat([df.source,df.target],ignore_index=True),sort=True);n=len(df);s=ids[:n];d=ids[n:];graph=csr_matrix((np.ones(n,dtype=np.uint8),(s,d)),shape=(len(labels),len(labels)));cnt,comp=connected_components(graph,directed=True,connection='strong');sizes=np.bincount(comp,minlength=cnt);mask=(comp[s]==comp[d])&(sizes[comp[s]]>=2);segments=pd.DataFrame({'s':s[mask],'d':d[mask],'component':comp[s[mask]]});routes=set()
 for _,grp in segments.groupby('component',sort=True):
  graph=nx.DiGraph();graph.add_edges_from(grp[['s','d']].itertuples(index=False,name=None))
  for cycle in nx.simple_cycles(graph,length_bound=3):
   if len(cycle) in (2,3):routes.add(canon(tuple(str(labels[x]) for x in cycle)))
 rr=[];members=[];edges=[]
 for i,route in enumerate(sorted(routes),1):
  rid=f'SHORT-{i:08d}';rr.append({'route_id':rid,'hop':len(route),'route':list(route)});members.extend({'route_id':rid,'account_id':x} for x in route);edges.extend({'route_id':rid,'source':route[j],'target':route[(j+1)%len(route)]} for j in range(len(route)))
 rr=pd.DataFrame(rr);members=pd.DataFrame(members);edges=pd.DataFrame(edges);O.mkdir(mode=0o700);rr.to_parquet(O/'ROUTES.parquet',index=False);members.to_parquet(O/'MEMBERS.parquet',index=False);edges.to_parquet(O/'EDGES.parquet',index=False);summary={'status':'LABEL_BLIND_CANDIDATES_FROZEN','scope':'target window 2022-09-02 to 2022-09-18 16:19 exclusive','simple_directed_routes_by_length':{str(k):int(v) for k,v in rr.hop.value_counts().sort_index().items()},'accounts':int(members.account_id.nunique()),'full_scc_enumeration':True,'original_fivehop_context11_not_applicable_without_change':True,'not_combined_with_5hop_cohort':True,'labels_read':False,'elapsed_seconds':round(time.monotonic()-t,2),'source_sha256':sha(G)};(O/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n');(O/'SHA256.json').write_text(json.dumps({p.name:sha(p) for p in sorted(O.iterdir()) if p.is_file()},indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
