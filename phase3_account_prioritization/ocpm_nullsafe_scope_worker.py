"""Versioned recovery worker: NULL comparison plus explicit coverage classification."""
import hashlib
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1]
original = R/'src/ocpm_stream_batch_worker.py'
guard = json.loads((R/'outputs/amlworld_ocpm_global_source_guard_v1/SOURCE_SHA256.json').read_text())
assert hashlib.sha256(original.read_bytes()).hexdigest() == guard[str(original.relative_to(R))]
source = original.read_text()
target = " exec(compile(fsrc,str(FI),'exec'),{'__name__':'__main__','__file__':str(FI)})"
assert source.count(target) == 1
original_fi = "d=pd.DataFrame(rows).merge(olds,on='candidate_id',validate='one_to_one');valid=d.fi720_120_rederived_joint_fraction.notna();bad=d[valid & ~np.isclose(d.fi720_120_rederived_joint_fraction,d.E3_strict_relay_anchor_fraction,equal_nan=False)];assert len(bad)==0, bad[['account_id','fi720_120_rederived_joint_fraction','E3_strict_relay_anchor_fraction']].head().to_string()"
revised_fi = '''d=pd.DataFrame(rows).merge(olds,on='candidate_id',validate='one_to_one')
left=pd.to_numeric(d.fi720_120_rederived_joint_fraction,errors='raise').to_numpy(dtype=float)
right=pd.to_numeric(d.E3_strict_relay_anchor_fraction,errors='raise').to_numpy(dtype=float)
left_null=np.isnan(left);right_null=np.isnan(right);both_null=left_null & right_null;one_null=left_null ^ right_null
numeric_match=~(left_null | right_null) & np.isclose(left,right,equal_nan=False)
matches=both_null | numeric_match
raw_status=np.where(both_null,'MATCH_BOTH_NULL',np.where(one_null,'MISMATCH_ONE_NULL',np.where(numeric_match,'MATCH_NUMERIC','MISMATCH_NUMERIC')))
scope=d[['candidate_id']].merge(f[['candidate_id','boundary_complete']],on='candidate_id',validate='one_to_one').boundary_complete.to_numpy(dtype=bool)
nullcheck=pd.DataFrame({'candidate_id':d.candidate_id,'account_id':d.account_id,'left_null':left_null,'right_null':right_null,'raw_comparison':raw_status,'scope_comparable':scope})
valid=d.fi720_120_rederived_joint_fraction.notna()
bad=d[scope & ~matches]
assert len(bad)==0, bad[['account_id','fi720_120_rederived_joint_fraction','E3_strict_relay_anchor_fraction']].head().to_string()'''
inject = (
    ' fsrc=replace_once(fsrc,' + repr(original_fi) + ',' + repr(revised_fi) + ')\n'
    ' fsrc=replace_once(fsrc,' + repr("O.mkdir();d.to_parquet(O/'FI_MATCHED_CONTROLS.parquet',index=False)") + ','
    + repr("O.mkdir();nullcheck.to_parquet(O/'FI_NULL_COMPARISON_STATUS.parquet',index=False);d.to_parquet(O/'FI_MATCHED_CONTROLS.parquet',index=False)") + ')\n'
    + target
)
source = source.replace(target, inject, 1)
exec(compile(source, str(original), 'exec'), {'__name__':'__main__', '__file__':str(original)})
