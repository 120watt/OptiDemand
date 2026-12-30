"""Verify all 10 M5 store partitions and restore one local registry file."""

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq


def main():
    manifest = json.loads(Path("verification/checksums.json").read_text())
    for filename, expected in manifest.items():
        with open(filename, "rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != expected["sha256"]:
                raise ValueError(filename)
        if pq.ParquetFile(filename).metadata.num_rows != expected["rows"]:
            raise ValueError(filename)
    parts = [Path(k) for k in manifest if k.startswith("verification/m5/")]
    if len(parts) != 10 or sum(manifest[str(p.as_posix())]["rows"] for p in parts) != 59181090:
        raise ValueError("Incomplete M5 sales panel")
    target = Path("samples/Full_M5.parquet")
    tmp = target.with_suffix(".tmp")
    with pq.ParquetWriter(tmp, pq.read_schema(parts[0]), compression="zstd") as out:
        for p in parts:
            for batch in pq.ParquetFile(p).iter_batches(batch_size=65536):
                out.write_batch(batch)
    if pq.ParquetFile(tmp).metadata.num_rows != 59181090:
        raise ValueError("Incomplete output")
    tmp.replace(target)
    print("Verified", len(manifest), "files. Restored 59,181,090 M5 rows.")


if __name__ == "__main__":
    main()
