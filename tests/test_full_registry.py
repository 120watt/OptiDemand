from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from optidemand.api.schemas.datasets import ColumnMapping
from optidemand.api.services.ingestion import ingest_and_validate_file, preview_upload_file
from optidemand.api.services.local_sources import check_local_source
from optidemand.api.settings import APISettings


def test_full_local_verification(tmp_path: Path):
    settings = APISettings(environment="development")
    assert (
        settings.max_csv_rows == settings.max_upload_bytes == settings.max_request_body_bytes == 0
    )
    assert APISettings(environment="production").max_upload_bytes > 0
    path = tmp_path / "panel.parquet"
    rows = 500001
    table = pa.table(
        {
            "store_id": ["01"] * rows,
            "item_id": ["001"] * rows,
            "date": ["2021-05-01"] * rows,
            "units_sold": [1] * rows,
        }
    )
    pq.write_table(table, path)
    args = dict(fmt="parquet", original_filename=path.name, mapping=ColumnMapping(), max_rows=0)
    preview = preview_upload_file(path, **args)
    assert preview["estimated_rows"] == rows
    assert preview["validation_summary"]["accepted_rows"] == 100000
    result = ingest_and_validate_file(path, tmp_path / "out.parquet", **args)
    assert result.validation_report["raw_rows"] == rows
    assert result.row_count == 1
    row = pq.read_table(tmp_path / "out.parquet").to_pylist()[0]
    assert (row["item_id"], row["quantity"]) == ("001", rows)


def test_file_above_legacy_limit(tmp_path: Path):
    path = tmp_path / "wide.csv"
    with path.open("wb") as fh:
        fh.write(b"date,store_id,item_id,units_sold\n")
        fh.truncate(52 * 1024**2)
    assert check_local_source("file", "wide", str(path), origin="discovered")["importable"]
