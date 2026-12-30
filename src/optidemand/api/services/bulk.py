"""Disk-backed normalization of large local daily demand sources."""

from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from optidemand.api.errors import APIError


def normalize(path: Path, dest: Path, fmt: str, mapping, fields, max_columns, max_rows):
    from optidemand.api.services.ingestion import resolve_effective_column_mapping

    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as td, duckdb.connect() as db:
        db.execute("SET threads=1; SET memory_limit='1GB'; SET preserve_insertion_order=false")
        db.execute("SET temp_directory=?", [td])
        raw = (
            db.read_parquet(str(path))
            if fmt == "parquet"
            else db.read_csv(str(path), all_varchar=True)
        )
        if len(raw.columns) > max_columns:
            raise APIError(400, "too_many_columns", "Too many source columns.")
        m, diag = resolve_effective_column_mapping(mapping, set(raw.columns), fields)
        names = [v for v in m.values() if v is not None]
        if not set(names) <= set(raw.columns) or len(set(names)) != len(names):
            raise APIError(400, "invalid_column_mapping", "Check missing or repeated column names.")
        raw.create_view("raw_sales")

        def col(k, default="NULL"):
            return '"' + m[k].replace('"', '""') + '"' if m.get(k) else default

        db.execute(f"""CREATE VIEW source_rows AS SELECT
            trim({col("store_id")}::VARCHAR) AS store_id, trim({col("item_id")}::VARCHAR) AS item_id,
            try_cast({col("date")} AS DATE) AS date, try_cast({col("quantity")} AS DOUBLE) AS quantity,
            try_cast({col("price")} AS DOUBLE) AS price,
            coalesce(try_cast({col("promo")} AS BOOLEAN),false)::TINYINT AS promo,
            coalesce(try_cast({col("holiday")} AS BOOLEAN),false)::TINYINT AS holiday,
            coalesce(nullif(trim({col("category")}::VARCHAR),''),'GENERAL') AS category,
            coalesce(nullif(trim({col("region")}::VARCHAR),''),'UNKNOWN') AS region
            FROM raw_sales""")
        rows, bad = db.execute(
            """SELECT count(*), count(*) FILTER (WHERE nullif(store_id,'') IS NULL OR nullif(item_id,'') IS NULL OR date IS NULL OR quantity IS NULL OR quantity<0 OR NOT isfinite(quantity)) FROM source_rows"""
        ).fetchone()
        if max_rows and rows > max_rows:
            raise APIError(413, "too_many_rows", "Configured row limit exceeded.")
        if bad or not rows:
            raise APIError(
                422,
                "invalid_dataset",
                f"{bad} invalid rows in {rows} records. Use ISO dates and nonnegative daily demand.",
            )
        tmp = Path(td) / "daily.parquet"
        # Keep every occurrence of a daily key in one partition before aggregation.
        blocks = Path(td) / "blocks"
        db.sql("SELECT *, hash(store_id,item_id,date)%64 AS bucket FROM source_rows").write_parquet(
            str(blocks), partition_by=["bucket"], compression="zstd"
        )
        pieces = []
        for pos, block in enumerate(blocks.glob("bucket=*")):
            db.read_parquet(str(block / "*.parquet")).create_view("batch", replace=True)
            part = str(Path(td) / f"part{pos}.parquet")
            db.sql("""SELECT store_id,item_id,date,sum(quantity) AS quantity,
              avg(price) FILTER(WHERE isfinite(price) AND price>0) AS price,
              max(promo) AS promo,max(holiday) AS holiday,min(category) AS category,min(region) AS region
              FROM batch GROUP BY store_id,item_id,date""").write_parquet(part, compression="zstd")
            pieces.append(part)
        db.read_parquet(pieces).write_parquet(str(tmp), compression="zstd")
        db.read_parquet(str(tmp)).create_view("daily")
        n, series, stores, items, lo, hi, short, median, zeros, gaps, missing = db.execute("""
        WITH spans AS (SELECT store_id,item_id,count(*) n,min(date) lo,max(date) hi,
          count(*) FILTER(WHERE quantity=0) z,count(*) FILTER(WHERE price IS NULL) miss
          FROM daily GROUP BY store_id,item_id)
        SELECT sum(n),count(*),count(distinct store_id),count(distinct item_id),min(lo),max(hi),
          min(n),median(n),sum(z),sum(hi-lo+1-n),sum(miss) FROM spans""").fetchone()
        tmp.replace(dest)
    report = dict(
        raw_rows=rows,
        valid_rows_retained=n,
        dropped_invalid_rows=0,
        null_dates=0,
        invalid_dates=0,
        null_quantities=0,
        invalid_quantities=0,
        negative_quantities=0,
        null_or_blank_keys=0,
        duplicate_key_rows_aggregated=rows - n,
        unique_series_count=series,
        unique_stores_count=stores,
        unique_items_count=items,
        date_min=str(lo),
        date_max=str(hi),
        min_series_observations=short,
        median_series_observations=median,
        observed_zero_sales_rows=zeros,
        observed_zero_sales_pct=round(100 * zeros / n, 2),
        missing_calendar_dates_in_span=gaps,
        missing_price_rows=missing,
        null_price_rows=missing,
        invalid_or_nonpositive_price_rows=0,
        optional_columns_present={
            k: m.get(k) is not None for k in ("price", "promo", "holiday", "category", "region")
        },
        warnings=[
            "Heavy RAM usage. Full panel for verification. Use a Showcase subset for interactive modelling."
        ],
        data_limitations_disclosure="Recorded sales do not identify stockouts.",
        **diag,
    )
    return m, report
