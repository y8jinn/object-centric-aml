#!/usr/bin/env python3
"""Run isolated versions of validated LI adapters using fixed HI algorithms."""
from pathlib import Path
import hashlib,json,sys,types,time
import pandas as pd
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
stages={
 'fanin_candidates':('src/li_small_candidates.py',['fanin']),
 'cycle_candidates':('src/li_small_candidates.py',['cycle']),
 'cohort':('src/li_small_truth.py',['cohort']),
 'truth':('src/li_small_truth.py',['truth']),
 'splits':('src/li_group_splits.py',[]),
 'gfp_account':('src/li_reuse_hi_builders.py',['gfp_account']),
 'fanin_context':('src/li_reuse_hi_builders.py',['fanin_context']),
 'cycle_context':('src/li_cycle_context.py',[]),
 'cycle_search':('src/li_cycle_process12.py',['search']),
 'cycle_process':('src/li_cycle_process12.py',['extract']),
 'fanin_e123':('src/li_fanin_e123.py',[]),
 'fanin_batch_init':('src/li_fanin_execution_batch.py',['init']),
 'fanin_batch':('src/li_fanin_execution_batch.py',['batch']+sys.argv[2:]),
 'fanin_v2':('src/li_aggregate_hi_process.py',['v2']),
 'fanin_rich':('src/li_aggregate_hi_process.py',['rich']),
 'fanin_rich_stream':('src/li_aggregate_hi_process.py',['rich']),
 'fanin_rich_unique':('src/li_aggregate_hi_process.py',['rich']),
 'fanin_ledger_check':('src/li_role_ledger_check.py',[]),
 'fanin_assemble':('src/li_aggregate_hi_process.py',['assemble']),
 'overall_prepare':('src/li_overall_supervised.py',['prepare']),
 'overall_train':('src/li_overall_supervised.py',['train']+sys.argv[2:]),
 'overall_evaluate':('src/li_overall_supervised.py',['evaluate']),
}
assert len(sys.argv)>=2 and sys.argv[1] in stages;stage=sys.argv[1];name,args=stages[stage];path=R/name;text=path.read_text();original_sha=sha(path)
replacements=[('amlworld_li_small_validation_v1','amlworld_hi_medium_validation_v1'),('LI-Small','HI-Medium'),('01_input_v2','01_input'),('2022-09-17 15:29:00','2022-09-28 15:59:00'),('2022-09-17 15:29','2022-09-28 15:59'),('2022-09-17 15:28:00','2022-09-28 15:58:00'),('2022-09-17 15:28','2022-09-28 15:58'),('datetime(2022,9,17,15,29)','datetime(2022,9,28,15,59)'),('712688','2087786'),('6924049','31898238'),('5399242','27432253'),('scratch/li_','scratch/hi_medium_'),('LI_BATCH_DONE','HI_MEDIUM_BATCH_DONE')]
fi=O/'04_fanin_candidates/FANIN_CANDIDATES.parquet';co=O/'06_cohort/COHORT_LABEL_FREE.parquet';truth=O/'07_truth_v2/ACCOUNT_LABELS_EVALUATOR_ONLY.parquet'
if fi.exists():replacements.append(('82865',str(len(pd.read_parquet(fi,columns=['account_id'])))))
if co.exists():
 cohort=pd.read_parquet(co,columns=['account_id','cycle3']);replacements.extend([('540566',str(len(cohort))),('641',str(int(cohort.cycle3.sum())))])
if truth.exists():
 labels=pd.read_parquet(truth,columns=['label']);replacements.append(('4864',str(int(labels.label.sum()))))
used={}
for a,b in replacements:
 count=text.count(a)
 if count:text=text.replace(a,b);used[a]={'replacement':b,'occurrences':count}
# The candidate population is much larger than LI.  This changes only the
# overall process wall-clock allowance, never the original per-root limits.
if stage=='cycle_search':
 assert text.count('timeout=1800')==1
 text=text.replace('timeout=1800','timeout=14400')
 used['cycle_search_wall_clock_timeout']={'replacement':'14400 seconds (original LI 1800); per-root limits unchanged','occurrences':1}
if stage in ('fanin_v2','fanin_rich','fanin_rich_stream','fanin_rich_unique','fanin_assemble'):
 old="for d in sorted((E / 'batches').iterdir()):"
 new="for d in sorted((E/'batches').iterdir(), key=lambda p: int(p.name.split('_')[0])):"
 assert text.count(old)==1
 text=text.replace(old,new)
 used['numeric_batch_order']={'replacement':'sort by numeric batch start; preserves account order above 99999','occurrences':1}
if stage in ('fanin_v2','fanin_rich','fanin_rich_stream','fanin_rich_unique'):
 # DuckDB cannot read a zero-column Parquet even when it has zero rows.
 # Overlay only those files with typed zero-row equivalents; retain and hash
 # the originals, and continue validating original batch hashes first.
 import runpy
 overlay=O/'19_empty_witness_overlays'
 if stage=='fanin_v2':
  assert not overlay.exists()
  runpy.run_path(str(O/'prepare_empty_witness_overlays.py'))['prepare']()
 assert json.loads((overlay/'MANIFEST.json').read_text())['status']=='PASS'
 old = '    ro = roster()'
 new = (
     "    batches = [overlay / p.name if (overlay / p.name).is_dir() else p for p in batches]\n"
     "    ro = roster()"
 )
 new = "    overlay = O / '19_empty_witness_overlays'\n" + new
 assert text.count(old)==2
 text=text.replace(old,new)
 used['typed_zero_row_witness_views']={'replacement':'preserve original hashes; use typed empty Parquet only for zero-row zero-column witnesses','overlay_manifest_sha256':sha(overlay/'MANIFEST.json')}
if stage == 'fanin_rich':
    # The standard run validates the snapshot itself, without recovery manifests.
    old = """s = s.replace("memory_limit='4GB'", "memory_limit='48GB'")"""
    new = """s = replace(s, "memory_limit='4GB'", "memory_limit='160GB'")
    s = replace(s, "CREATE TEMP TABLE links AS WITH z AS", "CREATE TEMP VIEW links AS WITH z AS")"""
    assert text.count(old) == 1
    text = text.replace(old, new)
    used['outbound_snapshot'] = {'partitions': 32, 'key': 'out_tx', 'memory_limit': '160GB'}
if stage in ('fanin_rich_stream','fanin_rich_unique'):
 test=O/'RICH_LINKS_VIEW_TEST.json';assert json.loads(test.read_text())['status']=='PASS'
 old = '''s = s.replace("memory_limit='4GB'", "memory_limit='48GB'")'''
 if stage=='fanin_rich_unique':
  un=O/'OUTBOUND_UNIQUENESS_VALIDATION.json';ut=O/'RICH_UNIQUE_ANCHOR_COUNT_TEST.json';assert json.loads(un.read_text())['status']==json.loads(ut.read_text())['status']=='PASS'
  new='s=s.replace("memory_limit=\'4GB\'","memory_limit=\'160GB\'");s=replace(s,"CREATE TEMP TABLE links AS WITH z AS","CREATE TEMP VIEW links AS WITH z AS");s=replace(s,"count(DISTINCT anchor_txid) anchors","count(*) anchors");'
  used['unique_anchor_count']={'replacement':'count(*) equals count distinct anchor per account/out TX; all 11,262,006 witness lists checked for duplicates','uniqueness_sha256':sha(un),'test_sha256':sha(ut)}
 else:new='s=s.replace("memory_limit=\'4GB\'","memory_limit=\'96GB\'");s=replace(s,"CREATE TEMP TABLE links AS WITH z AS","CREATE TEMP VIEW links AS WITH z AS");'
 assert text.count(old)==1
 text=text.replace(old,new)
 used['stream_exact_links']={'replacement':'same links SELECT as view rather than materialized table; unchanged feature formulas','test_sha256':sha(test)}
if stage == 'fanin_assemble' and (O/'adapter_manifest/fanin_rich.json').exists():
    old = 'DuckDB memory 48GB'
    assert text.count(old) == 1
    text = text.replace(old, '32 verified outbound TX partitions, DuckDB memory 160GB')
    used['outbound_snapshot'] = {'partitions': 32, 'key': 'out_tx'}
elif stage=='fanin_assemble' and (O/'RICH_UNIQUE_RECOVERY_READY.json').exists():
 old='DuckDB memory 48GB'
 new='Streaming links with verified unique anchor references and DuckDB 160GB; same feature equations'
 assert text.count(old)==1
 text=text.replace(old,new)
 used['unique_provenance']={'replacement':new,'recovery_manifest_sha256':sha(O/'RICH_UNIQUE_RECOVERY_READY.json')}
elif stage=='fanin_assemble' and (O/'RICH_STREAM_RECOVERY_READY.json').exists():
 old='DuckDB memory 48GB'
 new='Streaming links view with DuckDB memory 96GB after disk guard; same feature equations'
 assert text.count(old)==1
 text=text.replace(old,new)
 used['stream_provenance']={'replacement':new,'recovery_manifest_sha256':sha(O/'RICH_STREAM_RECOVERY_READY.json')}
# K follows the original task's candidate-size 5% policy; not hard-coded to LI.
if stage in ('overall_prepare','overall_train','overall_evaluate'):
 assert co.exists(); k=len(cohort)//20;assert k>3033
 text=text.replace("'k':[3033,27028]",f"'k':[3033,{k}]")
metadata={'stage':stage,'original_adapter':name,'original_adapter_sha256':original_sha,'wrapper_sha256':sha(Path(__file__)),'text_replacements':used,'changed_scope':'paths, archived period, observed row/account/candidate guards, and data-dependent K only; underlying HI feature algorithms and grouping/model rules remain unchanged','arguments':args,'generated_source_sha256':hashlib.sha256(text.encode()).hexdigest()}
md=O/'adapter_manifest';md.mkdir(exist_ok=True);tag=stage+'_'+'_'.join(args[1:]) if stage in ('fanin_batch','overall_train') else stage;mf=md/(tag+'.json');assert not mf.exists(),f'Existing stage attempt: inspect before retry {mf}';mf.write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+'\n')
print('ADAPTER',json.dumps(metadata,ensure_ascii=False),flush=True)
mod=types.ModuleType('hi_medium_reused_'+stage);mod.__file__=str(path);mod.__name__='__main__';sys.argv=[str(path)]+args;exec(compile(text,str(path),'exec'),mod.__dict__)
