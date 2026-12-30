"""Write complete local daily demand panels without distributing original data."""

from pathlib import Path

import duckdb
import pandas as pd

OUT = Path("samples")
ROOT = Path("data/external_test")


def main():
    with duckdb.connect() as db:
        db.execute("SET threads=2; SET memory_limit='1GB'; SET preserve_insertion_order=false")

        def write(name, query):
            path = OUT / f"Full_{name}.parquet"
            tmp = path.with_suffix(".tmp")
            db.execute(
                f"COPY ({query}) TO '{tmp.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 65536)"
            )
            count = db.read_parquet(str(tmp)).count("*").fetchone()[0]
            if name == "M5" and count != 30490 * 1941:
                raise ValueError("Unexpected M5 panel size")
            tmp.replace(path)
            print(name, count, path.stat().st_size, flush=True)

        write(
            "M5",
            """
        SELECT store_id,item_id,cat_id AS category,state_id AS region,
               DATE '2011-01-29' + (substr(day_id,3)::INTEGER-1) AS date, units_sold::INTEGER AS units_sold
        FROM (UNPIVOT (SELECT * FROM read_csv_auto('data/raw/m5/sales_train_evaluation.csv',sample_size=500)
            ) ON COLUMNS('^d_[0-9]+$') INTO NAME day_id VALUE units_sold)
        """,
        )
        write(
            "Store_Item",
            f"SELECT date,store::VARCHAR store_id,item::VARCHAR item_id,sales units_sold FROM read_csv_auto('{ROOT.as_posix()}/store_item_demand_train.csv')",
        )
        retail = pd.read_csv(
            ROOT / "online_retail_uci.csv",
            encoding="latin1",
            usecols=["Country", "StockCode", "InvoiceDate", "Quantity", "UnitPrice"],
            dtype={"StockCode": str},
        )
        retail["date"] = pd.to_datetime(retail.InvoiceDate, format="%m/%d/%Y %H:%M").dt.date
        db.register("retail", retail)
        write(
            "Online_Retail",
            """SELECT Country store_id,StockCode item_id,date,sum(Quantity)::BIGINT units_sold,avg(UnitPrice) unit_price
          FROM retail WHERE Quantity>0 AND UnitPrice>=0 GROUP BY ALL""",
        )
        orders = pd.read_csv(
            ROOT / "superstore_sales.csv",
            encoding="latin1",
            usecols=["Region", "Product ID", "Order Date", "Quantity", "Category", "Sales"],
        )
        db.register("orders", orders)
        write(
            "Superstore",
            """SELECT Region store_id,"Product ID" item_id,"Order Date"::DATE AS date,
            sum(Quantity)::BIGINT units_sold, sum(Sales)/sum(Quantity) unit_price, max(Category) category
            FROM orders GROUP BY ALL""",
        )


if __name__ == "__main__":
    main()
