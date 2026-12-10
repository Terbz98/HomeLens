"""Building permits as a sign of recent work on a house (remodels, additions, new kitchens).

The county record says how big and how old a house is, but a big remodel shows up there late or not at all.
A permit for it is public as soon as it is issued. Two inputs come out of this module, for the years before
the date being priced:

    permit_cost_log_5y   log(1 + total estimated cost of the house's building permits issued in the 5 years
                         before that date)
    permit_count_5y      how many there were

Only permits issued before the date being priced are used (at least 30 days before, so work done for the
sale itself does not leak in).

Sources (open data):
    Seattle        data.seattle.gov "Building Permits" (76t5-zqzr), single family and duplex permits,
                   matched to parcels by street address
    San Francisco  DataSF "Building Permits" (i98e-djp9), matched to parcels by block and lot
"""
import argparse
import re
import sys
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd

from core.paths import RAW_DIR
from pipeline.download import download_file, provenance_entry, record_provenance

PERMIT_COLUMNS = ["permit_cost_log_5y", "permit_count_5y"]
WINDOW_YEARS = 5
MIN_GAP_DAYS = 30

SEATTLE_URL = "https://data.seattle.gov/resource/76t5-zqzr.csv?" + urlencode({
    "$select": "permitnum,permittypemapped,permittypedesc,estprojectcost,issueddate,originaladdress1,statuscurrent",
    "$where": "permitclass='Single Family/Duplex' AND permittypemapped='Building' AND issueddate IS NOT NULL",
    "$limit": 400000, "$order": "permitnum"})
SF_URL = "https://data.sf.gov/resource/i98e-djp9.csv?" + urlencode({
    "$select": "permit_number,permit_type_definition,block,lot,estimated_cost,revised_cost,issued_date,status",
    "$where": "issued_date IS NOT NULL AND (existing_use='1 family dwelling' OR proposed_use='1 family dwelling')",
    "$limit": 600000, "$order": "permit_number"})


def raw_path(raw: Path, city: str) -> Path:
    return Path(raw) / "permits" / ("%s_building_permits.csv" % city)


def download(raw: Path = RAW_DIR) -> None:
    for city, url, note in (("seattle", SEATTLE_URL, "City of Seattle open data"), ("san_francisco", SF_URL, "DataSF PDDL")):
        path = raw_path(raw, city)
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading %s building permits" % city, flush=True)
        download_file(url, path)
        record_provenance(path.parent, path.stem, provenance_entry(path, url, "Building permits", note, True))


def street_key(address) -> str:
    """'209 N 41st St, Seattle, WA 98103' and '209 N 41ST ST' -> '209 N 41ST ST'."""
    street = str(address).split(",")[0].upper()
    street = re.sub(r"[^A-Z0-9 ]", " ", street)
    return re.sub(r"\s+", " ", street).strip()


def seattle_permits(raw: Path, parcels: pd.DataFrame) -> pd.DataFrame:
    """Seattle building permits matched to a parcel by street address: property_id, issued, cost."""
    p = pd.read_csv(raw_path(raw, "seattle"), dtype=str)
    p = p[~p["statuscurrent"].fillna("").str.contains("Canceled|Withdrawn", case=False)]
    p["key"] = p["originaladdress1"].map(street_key)
    keys = parcels.assign(key=parcels["address"].map(street_key)).drop_duplicates("key", keep=False)
    p = p.merge(keys[["key", "property_id"]], on="key", how="inner")
    return pd.DataFrame({"property_id": p["property_id"],
                         "issued": pd.to_datetime(p["issueddate"], errors="coerce").dt.normalize(),
                         "cost": pd.to_numeric(p["estprojectcost"], errors="coerce").fillna(0).clip(lower=0)}
                        ).dropna(subset=["issued"])


def san_francisco_permits(raw: Path) -> pd.DataFrame:
    """San Francisco building permits matched to a parcel by block and lot."""
    from pipeline.san_francisco import parcel_key
    p = pd.read_csv(raw_path(raw, "san_francisco"), dtype=str)
    p = p[~p["status"].fillna("").str.contains("cancel|withdrawn|expired", case=False)]
    p["property_id"] = (p["block"].fillna("") + p["lot"].fillna("")).map(parcel_key)
    cost = pd.to_numeric(p["revised_cost"], errors="coerce").fillna(pd.to_numeric(p["estimated_cost"], errors="coerce"))
    out = pd.DataFrame({"property_id": p["property_id"],
                        "issued": pd.to_datetime(p["issued_date"], errors="coerce").dt.normalize(),
                        "cost": cost.fillna(0).clip(lower=0)})
    return out[out["property_id"] != ""].dropna(subset=["issued"])


def add_permits(rows: pd.DataFrame, permits: pd.DataFrame) -> pd.DataFrame:
    """rows: property_id, record_date. Adds PERMIT_COLUMNS (0 when the house had no permit in the window)."""
    df = rows.copy()
    when = pd.to_datetime(df["record_date"])
    by_house = {pid: g for pid, g in permits.groupby("property_id")}
    cost = np.zeros(len(df))
    count = np.zeros(len(df))
    for i, (pid, date) in enumerate(zip(df["property_id"].astype(str), when)):
        g = by_house.get(pid)
        if g is None:
            continue
        start = date - pd.DateOffset(years=WINDOW_YEARS)
        end = date - pd.Timedelta(days=MIN_GAP_DAYS)
        inside = g[(g["issued"] >= start) & (g["issued"] <= end)]
        cost[i] = inside["cost"].sum()
        count[i] = len(inside)
    df["permit_cost_log_5y"] = np.log1p(cost)
    df["permit_count_5y"] = count
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        download()
    return 0


if __name__ == "__main__":
    sys.exit(main())
