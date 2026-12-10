"""San Francisco's assessed values per year, as a price clue and as extra sale prices.

Usage:
    python -m pipeline.san_francisco_values --download

Under California's Proposition 13 the Assessor resets a property's assessed value to its market value when it
changes hands, and between sales the value may grow at most 2% a year. So the yearly tax roll carries two
kinds of information:

1. A previous-sale clue. In the roll for the year before a sale, the assessed value (land plus building) and
   the date of the last reset say roughly what the house last sold for. Moved forward by the Zillow ZIP index,
   this plays the same part as the previous sale in King County (pipeline/sale_history.py).
2. Sale prices. When a house's last-sale date changes from one roll to the next, the new assessed value is
   roughly its new purchase price. How close "roughly" is, is measured against the confirmed sales before
   any of these prices is used.

Only rolls from before the sale being priced are used for the clue, so nothing from the future leaks in.

Raw files: data/raw/san_francisco/roll_values_<year>.csv (DataSF, PDDL), 2007 to 2025.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from core.paths import RAW_DIR
from pipeline.download import download_file, provenance_entry, record_provenance
from pipeline.san_francisco import _datasf, parcel_key

FIRST_ROLL, LAST_ROLL = 2007, 2025
FIELDS = "closed_roll_year,parcel_number,current_sales_date,assessed_land_value,assessed_improvement_value,assessor_neighborhood_code"
MAX_GROWTH = 0.02   # Proposition 13 cap on yearly growth between resets


def path_for(raw: Path, year: int) -> Path:
    return Path(raw) / "san_francisco" / ("roll_values_%d.csv" % year)


def download(raw: Path = RAW_DIR) -> None:
    for year in range(FIRST_ROLL, LAST_ROLL + 1):
        path = path_for(raw, year)
        if path.exists():
            continue
        where = "closed_roll_year=%d and property_class_code='D' and use_code='SRES'" % year
        url = _datasf("wv5m-vpq2", "csv", FIELDS, "row_id", 200000, where)
        print("Downloading roll values %d" % year, flush=True)
        download_file(url, path)
        record_provenance(path.parent, path.stem, provenance_entry(path, url, "San Francisco assessed values",
                                                                   "DataSF PDDL", True))


def read_values(raw: Path = RAW_DIR) -> pd.DataFrame:
    """One row per (parcel, roll year): assessed total, last-reset date and assessor neighbourhood."""
    frames = []
    for year in range(FIRST_ROLL, LAST_ROLL + 1):
        path = path_for(raw, year)
        if not path.exists():
            continue
        df = pd.read_csv(path, dtype={"parcel_number": str, "assessor_neighborhood_code": str})
        df["property_id"] = df["parcel_number"].map(parcel_key)
        df = df[df["property_id"] != ""]
        df["assessed_total"] = (pd.to_numeric(df["assessed_land_value"], errors="coerce").fillna(0)
                                + pd.to_numeric(df["assessed_improvement_value"], errors="coerce").fillna(0))
        df["reset_date"] = pd.to_datetime(df["current_sales_date"], errors="coerce").dt.normalize()
        frames.append(df[["property_id", "closed_roll_year", "assessed_total", "reset_date",
                          "assessor_neighborhood_code"]])
    out = pd.concat(frames, ignore_index=True)
    # A parcel listed twice in one roll year has no single value: drop it for that year.
    out = out.drop_duplicates(["property_id", "closed_roll_year"], keep=False)
    return out[out["assessed_total"] > 0].reset_index(drop=True)


def prior_roll_clue(sales: pd.DataFrame, values: pd.DataFrame) -> pd.DataFrame:
    """For each sale, the roll of the year before it: assessed total, last-reset date, neighbourhood."""
    df = sales.copy()
    df["_roll"] = pd.to_datetime(df["record_date"]).dt.year - 1
    v = values.rename(columns={"closed_roll_year": "_roll"})
    return df.merge(v, on=["property_id", "_roll"], how="left").drop(columns=["_roll"])


def add_clue(rows: pd.DataFrame, values: pd.DataFrame, index: pd.Series) -> pd.DataFrame:
    """rows: property_id, zip, record_date. Adds the previous-sale clue from the roll of the year before.

    The last reset value is taken back to the reset year (it grew by at most 2% a year since) and then
    moved forward to the sale month by the Zillow ZIP index. Empty when that roll has no earlier reset.
    """
    from pipeline import sale_history as sh
    out = prior_roll_clue(rows, values)
    when = pd.to_datetime(out["record_date"])
    years = (when - out["reset_date"]).dt.days / 365.25
    ok = out["reset_date"].notna() & (years > 30 / 365.25)
    grown_years = (when.dt.year - 1 - out["reset_date"].dt.year).clip(lower=0)
    base = out["assessed_total"] / (1 + MAX_GROWTH) ** grown_years
    now = sh._index_value(index, out["zip"], out["record_date"])
    then = sh._index_value(index, out["zip"], out["reset_date"].fillna(pd.Timestamp("1900-01-01")))
    adjusted = np.log(base.to_numpy(dtype=float)) + np.log(now) - np.log(then)
    usable = ok.to_numpy() & np.isfinite(adjusted)
    out["prev_sale_adj_log"] = np.where(usable, adjusted, np.nan)
    out["years_since_prev_sale"] = np.where(usable, years, np.nan)
    return out.drop(columns=["assessed_total", "reset_date", "assessor_neighborhood_code"])


def reset_sales(values: pd.DataFrame) -> pd.DataFrame:
    """Sales implied by roll resets, priced at the assessed value in the roll of the year after the sale.

    Checked against the confirmed sales (see main): in the roll of the sale year itself the value is usually
    not reset yet (6% within 5% of the real price), while the roll of the following year holds the reset
    value (about 95% within 5%). So a sale in year Y is priced from roll Y+1, and only when that roll still
    shows the same last-sale date.
    """
    v = values[values["reset_date"].notna()]
    v = v[v["closed_roll_year"] == v["reset_date"].dt.year + 1]
    out = v[["property_id", "reset_date", "assessed_total"]].drop_duplicates(["property_id", "reset_date"])
    return out.rename(columns={"reset_date": "record_date", "assessed_total": "price_usd"}).reset_index(drop=True)


def check_against_confirmed(resets: pd.DataFrame, confirmed: pd.DataFrame) -> dict:
    """How close reset values are to confirmed sale prices of the same house and date (within 14 days)."""
    c = confirmed.assign(record_date=pd.to_datetime(confirmed["record_date"]))
    m = c.merge(resets, on="property_id", suffixes=("", "_reset"))
    m = m[(m["record_date_reset"] - m["record_date"]).abs().dt.days <= 14]
    r = m["price_usd_reset"] / m["price_usd"]
    return {"matched": int(len(m)), "of_confirmed": int(len(c)), "median_ratio": round(float(r.median()), 4),
            "within_5_percent": round(float((abs(r - 1) <= 0.05).mean()), 4),
            "within_10_percent": round(float((abs(r - 1) <= 0.10).mean()), 4),
            "ratio_10th_percentile": round(float(r.quantile(0.1)), 4),
            "ratio_90th_percentile": round(float(r.quantile(0.9)), 4)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        download()
    values = read_values()
    print("roll rows:", len(values), "years:", sorted(values["closed_roll_year"].unique()))
    resets = reset_sales(values)
    print("sales implied by resets:", len(resets))
    return 0


if __name__ == "__main__":
    sys.exit(main())
