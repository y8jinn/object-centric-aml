"""Recovery candidate: unchanged worker plus NULL-safe FI validation, no feature change."""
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
before = 'np.isclose(d.fi720_120_rederived_joint_fraction,d.E3_strict_relay_anchor_fraction,equal_nan=False)'
after = "np.isclose(pd.to_numeric(d.fi720_120_rederived_joint_fraction,errors='raise').to_numpy(dtype=float),pd.to_numeric(d.E3_strict_relay_anchor_fraction,errors='raise').to_numpy(dtype=float),equal_nan=False)"
inject = ' fsrc=replace_once(fsrc,' + repr(before) + ',' + repr(after) + ')\n' + target
source = source.replace(target, inject, 1)
exec(compile(source, str(original), 'exec'), {'__name__':'__main__', '__file__':str(original)})
