"""Daily hierarchical raw demand aggregates (strictly pre-shift; joined causally per horizon)."""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb

from optidemand.data.config import DataPipelineConfig
from optidemand.features.splits import assert_no_holdout_access

logger = logging.getLogger("optidemand.features.hierarchy")


def build_daily_hierarchy_aggregates(
    cfg: DataPipelineConfig,
    output_dir: Path,
    max_d_num: int,
    allow_holdout: bool = False,
) -> dict[str, Path]:
    """Compute compact daily active-mean tables per hierarchy level up to `max_d_num`.

    NOTE: These tables store RAW daily active means at day `d_num`.
    They MUST be shifted by `>= horizon_shift` before joining to target day `t` so that
    only history strictly `<= t - horizon_shift <= origin_d` is visible.
    """
    assert_no_holdout_access(max_d_num, allow_holdout=allow_holdout)
    output_dir.mkdir(parents=True, exist_ok=True)

    sales_glob = (cfg.dataset.sales_parquet_dir / "*" / "*.parquet").as_posix()
    dim_items = cfg.dataset.dim_items_parquet.as_posix()
    dim_stores = cfg.dataset.dim_stores_parquet.as_posix()

    con = duckdb.connect(":memory:")
    paths: dict[str, Path] = {}
    try:
        con.execute("SET threads = 4")
        con.execute("SET memory_limit = '3GB'")
        con.execute("SET preserve_insertion_order = false")
        con.execute(
            f"CREATE VIEW sales AS SELECT store_idx, item_idx, d_num, sales, is_pre_launch_price "
            f"FROM read_parquet('{sales_glob}', hive_partitioning=true) WHERE d_num <= {max_d_num}"
        )
        con.execute(f"CREATE VIEW dim_items AS SELECT * FROM read_parquet('{dim_items}')")
        con.execute(f"CREATE VIEW dim_stores AS SELECT * FROM read_parquet('{dim_stores}')")

        # Integer category/dept/state lookup tables (deterministic ordering)
        p_store = output_dir / "hier_store_daily.parquet"
        con.execute(
            f"""
            COPY (
                SELECT store_idx, d_num,
                       CAST(AVG(CASE WHEN NOT is_pre_launch_price THEN sales END) AS FLOAT) AS store_daily_mean
                FROM sales
                GROUP BY store_idx, d_num
                ORDER BY store_idx, d_num
            ) TO '{p_store.as_posix()}' (FORMAT PARQUET, COMPRESSION 'ZSTD')
            """
        )
        paths["store"] = p_store

        p_state = output_dir / "hier_state_daily.parquet"
        con.execute(
            f"""
            COPY (
                SELECT st.state_id, s.d_num,
                       CAST(AVG(CASE WHEN NOT s.is_pre_launch_price THEN s.sales END) AS FLOAT) AS state_daily_mean
                FROM sales s JOIN dim_stores st ON s.store_idx = st.store_idx
                GROUP BY st.state_id, s.d_num
                ORDER BY st.state_id, s.d_num
            ) TO '{p_state.as_posix()}' (FORMAT PARQUET, COMPRESSION 'ZSTD')
            """
        )
        paths["state"] = p_state

        p_store_cat = output_dir / "hier_store_cat_daily.parquet"
        con.execute(
            f"""
            COPY (
                SELECT s.store_idx, i.cat_id, s.d_num,
                       CAST(AVG(CASE WHEN NOT s.is_pre_launch_price THEN s.sales END) AS FLOAT) AS cat_store_daily_mean
                FROM sales s JOIN dim_items i ON s.item_idx = i.item_idx
                GROUP BY s.store_idx, i.cat_id, s.d_num
                ORDER BY s.store_idx, i.cat_id, s.d_num
            ) TO '{p_store_cat.as_posix()}' (FORMAT PARQUET, COMPRESSION 'ZSTD')
            """
        )
        paths["store_cat"] = p_store_cat

        p_store_dept = output_dir / "hier_store_dept_daily.parquet"
        con.execute(
            f"""
            COPY (
                SELECT s.store_idx, i.dept_id, s.d_num,
                       CAST(AVG(CASE WHEN NOT s.is_pre_launch_price THEN s.sales END) AS FLOAT) AS dept_store_daily_mean
                FROM sales s JOIN dim_items i ON s.item_idx = i.item_idx
                GROUP BY s.store_idx, i.dept_id, s.d_num
                ORDER BY s.store_idx, i.dept_id, s.d_num
            ) TO '{p_store_dept.as_posix()}' (FORMAT PARQUET, COMPRESSION 'ZSTD')
            """
        )
        paths["store_dept"] = p_store_dept

        p_item = output_dir / "hier_item_daily.parquet"
        con.execute(
            f"""
            COPY (
                SELECT item_idx, d_num,
                       CAST(AVG(CASE WHEN NOT is_pre_launch_price THEN sales END) AS FLOAT) AS item_global_daily_mean
                FROM sales
                GROUP BY item_idx, d_num
                ORDER BY item_idx, d_num
            ) TO '{p_item.as_posix()}' (FORMAT PARQUET, COMPRESSION 'ZSTD')
            """
        )
        paths["item"] = p_item
    finally:
        con.close()

    total_mb = sum(p.stat().st_size for p in paths.values()) / (1024**2)
    logger.info("Built daily hierarchy aggregates (max_d=%d): %.2f MB", max_d_num, total_mb)
    return paths
