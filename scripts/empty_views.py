"""Apply the same typed empty-table policy across datasets."""

from workspace import WORK
import runpy, sys

stage = runpy.run_path(
    str(WORK / "outputs/amlworld_hi_medium_validation_v1/prepare_empty_witness_overlays.py")
)
prepare = stage["prepare"]
folder = WORK / sys.argv[1]
prepare.__globals__.update(
    O=folder, B=folder / "15_fanin_executions/batches", OUT=folder / "19_empty_witness_overlays"
)
prepare()
