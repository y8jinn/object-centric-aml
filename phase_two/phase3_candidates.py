#!/usr/bin/env python3
"""Freeze label-blind AMLworld Fan-in and bounded structural 5-hop account candidates.

Truth is joined only after candidate files are written. The full graph comes
from 334; September 1 is history, not part of candidate or truth scope.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import duckdb
import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GRAPH_DIR = ROOT / 'outputs/amlworld_account_event_ocel_v1/full'
TRUTH = ROOT / 'outputs/amlworld_evaluation_truth_v1/transaction_truth.parquet'
GFP = ROOT / 'outputs/amlworld_gfp_account_safe_v1/account_gfp.parquet'
START, END = '2022-09-02 00:00:00', '2022-09-18 16:19:00'

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def sqlpath(p):
    return "'" + str(p.resolve()).replace("'", "''") + "'"

def canon(route):
    route = tuple(route)
    return min(route[i:] + route[:i] for i in range(5))

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--outdir', type=Path, default=ROOT/'outputs/amlworld_phase3_first_paired_v1')
    args = ap.parse_args()
    out = args.outdir.resolve()
    if out.exists():
        raise FileExistsError(out)
    graph = GRAPH_DIR/'transaction_edges.parquet'
    gm = json.loads((GRAPH_DIR/'manifest.json').read_text())
    if gm.get('max_events_development_only') is not None or gm['interval'] != {'start_inclusive':'2022-09-01 00:00:00','end_exclusive':END}:
        raise ValueError('Complete 334 graph with frozen interval is required')
    con = duckdb.connect()
    con.execute('SET threads=2')
    con.execute("SET memory_limit='2GB'")
    g = f'read_parquet({sqlpath(graph)})'
    con.execute(f'''CREATE TEMP TABLE target_edges AS SELECT txid, minute, source, target
                   FROM {g} WHERE minute >= CAST(? AS TIMESTAMP) AND minute < CAST(? AS TIMESTAMP)''',[START,END])
    target_n = con.execute('SELECT count(*) FROM target_edges').fetchone()[0]
    if target_n != 3963424:
        raise ValueError(f'Unexpected target scope: {target_n}')
    fan = con.execute('''SELECT target AS account_id, count(*) AS nonself_inbound_count,
                        count(DISTINCT source) AS distinct_sender_count
                        FROM target_edges WHERE source<>target GROUP BY target
                        HAVING count(DISTINCT source)>=3 ORDER BY target''').df()
    fan.insert(0,'candidate_id','FI|'+fan.account_id)
    fan.insert(2,'typology','fan_in')
    # Cycle signatures use only target-window, nonself directed pairs. Enumeration
    # is restricted to complete SCCs of at most 12 accounts, as in PoC.
    pairs = con.execute('SELECT DISTINCT source,target FROM target_edges WHERE source<>target').df()
    net = nx.DiGraph()
    net.add_edges_from(pairs.itertuples(index=False, name=None))
    components = list(nx.strongly_connected_components(net))
    size_hist = {}
    routes = set()
    for component in components:
        n = len(component)
        if n > 1:
            size_hist[n] = size_hist.get(n,0)+1
        if 5 <= n <= 12:
            sub = net.subgraph(component)
            for route in nx.simple_cycles(sub, length_bound=5):
                if len(route)==5:
                    routes.add(canon(route))
    routes = sorted(routes)
    route_rows = [{'route_id':f'CY5R|{i:06d}', 'route':list(route),
                   'scc_max_size':12} for i,route in enumerate(routes,1)]
    membership = pd.DataFrame([{'route_id':r['route_id'],'account_id':a,
                                'candidate_id':'CY5|'+a}
                               for r in route_rows for a in r['route']])
    if membership.empty:
        raise ValueError('No scoped 5-hop routes; inspect scope before freezing')
    accounts = sorted(membership.account_id.unique())
    cycle = pd.DataFrame({'candidate_id':['CY5|'+a for a in accounts],
                          'account_id':accounts, 'typology':'cycle_5hop'})
    cycle['incident_route_count'] = cycle.account_id.map(membership.groupby('account_id').size()).astype(int)
    candidates = pd.concat([fan,cycle], ignore_index=True)
    candidates['observation_start'] = pd.Timestamp(START)
    candidates['observation_end'] = pd.Timestamp(END)
    candidates = candidates.sort_values('candidate_id').reset_index(drop=True)
    if candidates.candidate_id.duplicated().any() or candidates[['candidate_id','account_id']].isna().any().any():
        raise ValueError('Candidate key invalid')
    con.register('frozen_candidates',candidates)
    missing = con.execute(f'''SELECT count(*) FROM frozen_candidates c LEFT JOIN read_parquet({sqlpath(GFP)}) g
                              USING(account_id) WHERE g.account_id IS NULL''').fetchone()[0]
    if missing:
        raise ValueError(f'{missing} candidate accounts absent from GFP table')
    out.mkdir(parents=True,exist_ok=False)
    candidates.to_parquet(out/'candidates.parquet',index=False)
    membership.to_parquet(out/'cycle_incident_routes.parquet',index=False)
    pd.DataFrame(route_rows).to_parquet(out/'cycle_routes.parquet',index=False)
    route_edges = pd.DataFrame([{'route_id':r['route_id'],'source':r['route'][i],
                                 'target':r['route'][(i+1)%5]}
                                for r in route_rows for i in range(5)])
    route_edges.to_parquet(out/'cycle_route_edges.parquet',index=False)
    candidate_hash = digest(out/'candidates.parquet')
    # Evaluator-only joins start here. Neither truth file nor label enters the
    # candidate SQL or saved candidate tables above.
    con.register('route_edges',route_edges)
    truth = f'read_parquet({sqlpath(TRUTH)})'
    con.execute(f'''CREATE TEMP TABLE fan_scope AS
        SELECT c.candidate_id,e.txid,t.is_laundering
        FROM frozen_candidates c JOIN target_edges e ON e.target=c.account_id AND e.source<>e.target
        JOIN {truth} t USING(txid) WHERE c.typology='fan_in' ''')
    con.execute(f'''CREATE TEMP TABLE cycle_scope AS
        SELECT r.route_id,e.txid,t.is_laundering
        FROM route_edges r JOIN target_edges e USING(source,target)
        JOIN {truth} t USING(txid)''')
    con.execute(f"COPY (SELECT * FROM fan_scope ORDER BY candidate_id,txid) TO {sqlpath(out/'fanin_scope_tx_truth.parquet')} (FORMAT PARQUET,COMPRESSION ZSTD)")
    con.execute(f"COPY (SELECT * FROM cycle_scope ORDER BY route_id,txid) TO {sqlpath(out/'cycle_route_tx_truth.parquet')} (FORMAT PARQUET,COMPRESSION ZSTD)")
    con.register('incident',membership)
    con.execute('''CREATE TEMP TABLE candidate_truth AS
        SELECT candidate_id,CAST(max(is_laundering) AS INTEGER) AS label FROM fan_scope GROUP BY candidate_id
        UNION ALL
        SELECT i.candidate_id,CAST(max(s.is_laundering) AS INTEGER) AS label
        FROM incident i JOIN cycle_scope s USING(route_id) GROUP BY i.candidate_id''')
    con.execute(f"COPY (SELECT * FROM candidate_truth ORDER BY candidate_id) TO {sqlpath(out/'candidate_truth.parquet')} (FORMAT PARQUET,COMPRESSION ZSTD)")
    con.execute(f"COPY (SELECT route_id,CAST(max(is_laundering) AS INTEGER) AS label FROM cycle_scope GROUP BY route_id ORDER BY route_id) TO {sqlpath(out/'cycle_route_truth.parquet')} (FORMAT PARQUET,COMPRESSION ZSTD)")
    counts = con.execute('''SELECT c.typology,count(*) AS n,
           sum(CASE WHEN t.label=1 THEN 1 ELSE 0 END) AS positive,
           sum(CASE WHEN t.label=0 THEN 1 ELSE 0 END) AS negative,
           sum(CASE WHEN t.candidate_id IS NULL THEN 1 ELSE 0 END) AS missing_truth
           FROM frozen_candidates c LEFT JOIN candidate_truth t USING(candidate_id)
           GROUP BY c.typology ORDER BY c.typology''').fetchall()
    if any(row[4] for row in counts):
        raise ValueError('Missing candidate truth')
    result = {'status':'candidates_and_truth_frozen','graph':str(graph),'graph_manifest':str(GRAPH_DIR/'manifest.json'),
              'target_window':[START,END],'target_transactions':target_n,'labels_used_for_candidate_generation':False,
              'fan_in_rule':'nonself incoming target-window transactions with >=3 distinct senders',
              'cycle_rule':'simple directed 5-account closed route, rotation-canonical; target-window pairs; only SCCs of size 5..12 enumerated',
              'cycle_large_scc_coverage':'excluded; never claim full-network 5-hop census',
              'cycle_scc_size_histogram':size_hist,'cycle_routes':len(routes),
              'cycle_incident_rows':len(membership),'candidate_counts':{k:{'total':n,'positive':int(p),'negative':int(q)} for k,n,p,q,_ in counts},
              'candidate_file_sha256':candidate_hash,'candidate_gfp_missing':missing,
              'truth_rule':{'fan_in':'any positive target-window nonself inbound transaction',
                            'cycle_5hop':'any positive transaction on any incident 5-hop route directed edge; all tx on each route edge are in scope'},
              'truth_source':str(TRUTH),'truth_is_evaluator_only':True,
              'model_training_performed':False}
    (out/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    con.close()
    print(json.dumps({'output':str(out),'target_transactions':target_n,'counts':result['candidate_counts'],
                      'cycle_routes':len(routes),'incident_rows':len(membership)},ensure_ascii=False),flush=True)

if __name__=='__main__':
    main()
