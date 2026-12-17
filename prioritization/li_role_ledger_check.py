#!/usr/bin/env python3
"""Check every retained selected-event role transition against LI ledger."""
import json
from pathlib import Path
import duckdb,pyarrow.parquet as pq
R=Path(__file__).resolve().parents[1];O=R/'outputs/amlworld_li_small_validation_v1';root=O/'15_fanin_executions';b=sorted((root/'batches').iterdir());expected=sum(pq.ParquetFile(x/'ROLE_TRANSITION_WITNESSES.parquet').metadata.num_rows for x in b);out=O/'17_fanin_rich_v2_memory_recovery/ROLE_TRANSITION_EVENTS.parquet';actual=pq.ParquetFile(out).metadata.num_rows;assert expected==actual,(expected,actual)
c=duckdb.connect();c.execute("SET memory_limit='24GB'");c.execute('SET threads=4');c.execute("SET temp_directory='scratch/li_role_ledger_check'")
c.execute('CREATE TEMP TABLE e AS SELECT txid,source,target,minute FROM read_parquet(?)',[str(O/'02_ocel_graph/transaction_edges.parquet')])
row=c.execute('''SELECT count(*) n,
 count(*) FILTER(WHERE a.txid IS NULL OR b.txid IS NULL) missing_tx,
 count(*) FILTER(WHERE a.txid IS NOT NULL AND NOT ((t.from_role='Send' AND t.object_account=a.source) OR (t.from_role='Receive' AND t.object_account=a.target))) wrong_from_role,
 count(*) FILTER(WHERE b.txid IS NOT NULL AND NOT ((t.to_role='Send' AND t.object_account=b.source) OR (t.to_role='Receive' AND t.object_account=b.target))) wrong_to_role,
 count(*) FILTER(WHERE a.txid IS NOT NULL AND b.txid IS NOT NULL AND (a.minute>=b.minute OR a.minute<>t.from_minute OR b.minute<>t.to_minute)) wrong_time
 FROM read_parquet(?) t LEFT JOIN e a ON a.txid=t.from_txid LEFT JOIN e b ON b.txid=t.to_txid''',[str(out)]).fetchone();assert row[0]==expected and not any(row[1:]),row
result={'status':'PASS','role_transitions_checked':row[0],'missing_tx':row[1],'wrong_from_role':row[2],'wrong_to_role':row[3],'wrong_time':row[4],'source_rows_equal_retained_rows':True,'scope':'selected-event transitions; no assertion that these are globally consecutive or same-funds transfers'};(root/'LEDGER_CHECK.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
