"""Check the raw archives or HI-Small model inputs against aggregate SHA-256 fingerprints."""

import argparse, hashlib, json
from workspace import ROOT, WORK


def digest(path):
    """Hash bytes without loading the entire raw ledger."""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def matrix_digest(path):
    """Hash ordered features with canonical missing and signed-zero values."""
    import numpy as np
    import pyarrow.parquet as pq

    h = hashlib.sha256()
    file = pq.ParquetFile(path)
    cols = file.schema_arrow.names[4:]
    h.update(json.dumps(cols).encode())
    for batch in file.iter_batches(batch_size=4096, columns=cols):
        values = np.array(batch.to_pandas(), dtype="<f4", order="C", copy=True)
        values[np.isnan(values)] = np.nan
        values[values == 0] = 0
        h.update(values.tobytes())
    return h.hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", choices=["HI-Small", "LI-Small", "HI-Medium", "matrices"])
    a = p.parse_args()
    expected = json.loads((ROOT / "config/fingerprints.json").read_text())[a.target]
    matrices = a.target == "matrices"
    for name, val in expected.items():
        actual = matrix_digest(WORK / name) if matrices else digest(WORK / "data/amlworld" / name)
        print(name, actual, flush=True)
        if actual != val:
            raise SystemExit(
                "Fingerprint mismatch. Inspect the source version, numerical precision and execution limits before interpreting results."
            )
