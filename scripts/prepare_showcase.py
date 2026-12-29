"""Prepare private, registry-ready daily sales panels. Run from the repo root."""

from pathlib import Path

import pandas as pd
from mini_benchmark import sample

ROOT = Path("data/external_test")
OUT = Path("samples")


def save(name, df):
    key = ["store_id", "item_id", "date"]
    df = df.sort_values(key)
    if df.empty or df.duplicated(key).any() or df.isna().any().any() or (df.units_sold < 0).any():
        raise ValueError(name)
    dest = OUT / f"Showcase_{name}.csv"
    tmp = dest.with_suffix(".tmp")
    df.to_csv(tmp, index=False, date_format="%Y-%m-%d")
    tmp.replace(dest)
    print(dest, len(df), df.date.min(), df.date.max(), flush=True)


def transactions(name, df, n):
    daily = df.groupby(["store_id", "item_id", "date"]).units_sold.sum()
    days = pd.date_range(df.date.min(), df.date.max())
    top = (
        daily.loc[daily.index.get_level_values("date") < days[len(days) // 2]]
        .groupby(level=[0, 1])
        .size()
        .nlargest(n)
    )
    idx = pd.MultiIndex.from_tuples(
        [(s, i, d) for s, i in top.index for d in days], names=daily.index.names
    )
    save(name, daily.reindex(idx, fill_value=0).reset_index())


def main():
    panel = sample()
    m = pd.DataFrame(panel.sales_wide.astype(int), columns=panel.dates)
    m[["store_id", "item_id", "category"]] = panel.meta_df.iloc[:, :3].to_numpy()
    save(
        "M5",
        m.melt(
            id_vars=["store_id", "item_id", "category"], var_name="date", value_name="units_sold"
        ),
    )
    d = pd.read_csv(ROOT / "store_item_demand_train.csv", parse_dates=["date"])
    d = d.loc[(d.store <= 2) & (d.date > d.date.max() - pd.Timedelta(days=504))]
    save(
        "Store_Item",
        d.rename(columns={"store": "store_id", "item": "item_id", "sales": "units_sold"}),
    )
    d = pd.read_csv(
        ROOT / "online_retail_uci.csv",
        usecols=["Country", "StockCode", "Quantity", "InvoiceDate", "UnitPrice"],
        encoding="latin1",
        dtype={"StockCode": str},
    )
    d = d.loc[
        (d.Country == "United Kingdom")
        & (d.Quantity > 0)
        & (d.UnitPrice > 0)
        & d.StockCode.str.fullmatch(r"[0-9]{5}[A-Za-z]*")
    ].copy()
    d["date"] = pd.to_datetime(d.InvoiceDate, format="%m/%d/%Y %H:%M").dt.normalize()
    transactions(
        "Online_Retail",
        d.rename(columns={"Country": "store_id", "StockCode": "item_id", "Quantity": "units_sold"}),
        60,
    )
    d = pd.read_csv(
        ROOT / "superstore_sales.csv",
        usecols=["Region", "Sub-Category", "Quantity", "Order Date"],
        encoding="latin1",
    )
    d["date"] = pd.to_datetime(d["Order Date"], format="%Y-%m-%d")
    transactions(
        "Superstore",
        d.rename(
            columns={"Region": "store_id", "Sub-Category": "item_id", "Quantity": "units_sold"}
        ),
        68,
    )


if __name__ == "__main__":
    main()
