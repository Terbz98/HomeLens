"""A house's previous sale as a price clue, for King County.

If a house sold before, that price, moved forward by how much prices in its ZIP have changed since, is a
strong clue to what it is worth now. Two inputs come out of this module:

    prev_sale_adj_log      log of the previous sale price, adjusted by the Zillow ZIP home value index from
                           the month of that sale to the month being priced (empty when there is none)
    years_since_prev_sale  how long ago that sale was

Only sales strictly before the one being priced are used (at least 30 days before, so the same deal
recorded twice never counts), so nothing from the future leaks in. A previous sale is ignored when the
county record says the house was built or renovated in or after that year: it was a different building.
The same open-market filter as the training sales is applied, without the 3-year window, from 2000 on
(the first month of the Zillow index).
"""
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from pipeline import build_dataset as bd

PREV_COLUMNS = ["prev_sale_adj_log", "years_since_prev_sale"]
FIRST_YEAR = 2000
MIN_GAP_DAYS = 30
ZHVI_FILE = "zillow/Zip_zhvi_uc_sfr_tier_0.33_0.67_sm_sa_month.csv"


def market_history(raw_dir: Path) -> pd.DataFrame:
    """Every open-market single-family sale of one parcel since 2000: property_id, sale_date, price."""
    s = bd.read_sales(raw_dir).dropna(subset=["sale_date"])
    s = s[s["sale_date"].dt.year >= FIRST_YEAR]
    per_deed = s.groupby("ExciseTaxNbr")["property_id"].transform("nunique")
    s = s[(per_deed == 1) & (s["SalePrice"] > 0)]
    s = s[(s["PrincipalUse"] == bd.KC_PRINCIPAL_USE_RESIDENTIAL)
          & (s["PropertyClass"] == bd.KC_PROPERTY_CLASS_RES_IMPROVED)
          & (s["PropertyType"] == bd.KC_PROPERTY_TYPE_SINGLE_FAMILY)]
    warning = s["SaleWarning"].fillna("").astype(str).str.strip()
    s = s[s["SaleInstrument"].isin(bd.KC_DEED_TYPES) & (s["SaleReason"] == bd.KC_SALE_REASON_NONE) & warning.eq("")]
    out = pd.DataFrame({"property_id": s["property_id"], "sale_date": s["sale_date"].dt.normalize(),
                        "price": s["SalePrice"].astype(float)})
    return out.drop_duplicates(["property_id", "sale_date"]).sort_values("sale_date").reset_index(drop=True)


def zip_index(raw_dir: Path, zips) -> pd.DataFrame:
    """Zillow ZIP home value per (zip, month) for the given ZIPs, every month since 2000."""
    path = Path(raw_dir) / ZHVI_FILE
    header = pd.read_csv(path, nrows=0).columns.tolist()
    months = [c for c in header if c not in bd.ZILLOW_META]
    df = pd.read_csv(path, usecols=["RegionName"] + months, dtype={"RegionName": str})
    df["zip"] = df["RegionName"].str.zfill(5)
    df = df[df["zip"].isin(set(zips))]
    long = df.melt(id_vars=["zip"], value_vars=months, var_name="month", value_name="zhvi")
    long["month"] = long["month"].str[:7]
    return long.dropna(subset=["zhvi"]).set_index(["zip", "month"])["zhvi"]


def _index_value(index: pd.Series, zips, dates) -> np.ndarray:
    keys = list(zip(pd.Series(zips).astype(str), pd.to_datetime(pd.Series(dates)).dt.strftime("%Y-%m")))
    return np.array([index.get(k, np.nan) for k in keys], dtype=float)


def add_previous_sale(sales: pd.DataFrame, history: pd.DataFrame, index: pd.Series,
                      features: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """sales: property_id, zip, record_date. Adds PREV_COLUMNS (NaN when there is no usable earlier sale)."""
    df = sales.copy()
    df["_date"] = pd.to_datetime(df["record_date"])
    df["_key"] = df["_date"] - pd.Timedelta(days=MIN_GAP_DAYS)
    left = df.reset_index().sort_values("_key")
    right = history.rename(columns={"sale_date": "_prev_date", "price": "_prev_price"}).sort_values("_prev_date")
    joined = pd.merge_asof(left, right, left_on="_key", right_on="_prev_date", by="property_id",
                           direction="backward", allow_exact_matches=True)
    joined = joined.set_index("index").sort_index()
    prev_date, prev_price = joined["_prev_date"], joined["_prev_price"]
    if features is not None:
        built = df["property_id"].map(features["year_built"])
        renovated = df["property_id"].map(features["year_renovated"])
        changed = (built >= prev_date.dt.year) | (renovated >= prev_date.dt.year)
        prev_price = prev_price.where(~changed)
    then = _index_value(index, df["zip"], prev_date.fillna(pd.Timestamp("1900-01-01")))
    now = _index_value(index, df["zip"], df["_date"])
    adjusted = np.log(prev_price.to_numpy(dtype=float)) + np.log(now) - np.log(then)
    ok = np.isfinite(adjusted) & prev_price.notna().to_numpy()
    df["prev_sale_adj_log"] = np.where(ok, adjusted, np.nan)
    df["years_since_prev_sale"] = np.where(ok, (df["_date"] - prev_date).dt.days.to_numpy() / 365.25, np.nan)
    return df.drop(columns=["_date", "_key"])


OLDER_SALES_FROM = 2015


def older_sales(history: pd.DataFrame, parcels: pd.DataFrame, before, since_year: int = OLDER_SALES_FROM) -> pd.DataFrame:
    """Open-market sales from `since_year` up to (not including) `before`, on the given parcels, in the import
    schema the models train on: property_id, zip, lat, lon, record_date, price_usd (plus city when given).

    They let a model learn from more years than the 3-year window. Measured on Seattle's newest 1,896 sales:
    adding the sales since 2015 lowered the average error by $5,204 (resampling range $825 to $9,594), with
    the same typical miss."""
    keep = ["property_id", "zip", "lat", "lon"] + (["city"] if "city" in parcels.columns else [])
    old = history[(history["sale_date"].dt.year >= since_year) & (history["sale_date"] < pd.Timestamp(before))]
    old = old.merge(parcels.drop_duplicates("property_id")[keep], on="property_id")
    return old.rename(columns={"sale_date": "record_date", "price": "price_usd"}).reset_index(drop=True)


def latest_previous_sale(houses: pd.DataFrame, history: pd.DataFrame, index: pd.Series, as_of: str,
                         features: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """For pricing today: each house's most recent earlier sale, adjusted to the month `as_of` (YYYY-MM-DD)."""
    frame = houses[["property_id", "zip"]].copy()
    frame["record_date"] = as_of
    out = add_previous_sale(frame, history, index, features)
    return out.set_index("property_id")[PREV_COLUMNS]
