"""Build Portland's detached house records and sale prices from public county and Metro data.

Usage:
    python -m pipeline.portland --download

Sources (no owner, buyer or seller name is ever requested):
    Multnomah County tax parcels        sale price, sale date, deed type, living area, lot, year built
    Metro RLIS public tax lots          city limits, position, and a second copy of the sale price to check against
    Metro RLIS building footprints      building type, stories, height, footprint area
    RealEstateDataset Multnomah County  bedrooms and bathrooms only, which neither public source publishes

Each parcel carries only its most recent sale, so a house appears at most once.
"""
import argparse
import csv
import json
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from core import portland as pdx
from core.features import SALE_PRICE_LIMITS
from core.paths import PROCESSED_DIR, RAW_DIR, REPORTS_DIR
from pipeline.download import provenance_entry, record_provenance
from pipeline.validate import has_blocking_problem, validate_records

FIRST_SALE_DATE = "2019-01-01"
# Warranty and special warranty deeds. Same idea as KC_DEED_TYPES for Seattle: ordinary market sales only.
DEED_TYPES = ("WD", "SWD")
# The deed on file must be the one from the recorded sale, not a later transfer.
MAX_DEED_DAYS = 60
SOURCE = "Multnomah County Assessment, Recording and Taxation (tax parcels)"
ROOMS_SOURCE = "RealEstateDataset Multnomah County (bedrooms and bathrooms)"
USER_AGENT = "Mozilla/5.0"
PAGE = 2000

_RLIS = "https://services2.arcgis.com/McQ0OlIABe29rJJy/arcgis/rest/services"
_COUNTY = ("https://services5.arcgis.com/x7DNZL1YqNQVNykA/arcgis/rest/services/"
           "Multnomah_County_Taxlot_Parcels/FeatureServer/0/query")
COUNTY_LICENSE = "Public layer published by Multnomah County GIS, for reference use. Not redistributed."
RLIS_LICENSE = "RLIS Open Database License (Metro). Not redistributed."
ROOMS_URL = "https://realestatedataset.com/data/latest/county=41051.csv"
ROOMS_FILE = "realestatedataset_multnomah.csv"

LAYERS: List[Dict] = [
    {"file": "county_houses.csv", "url": _COUNTY, "oid": "OBJECTID_1", "license": COUNTY_LICENSE,
     "where": "SITUSCITY='PORTLAND' AND IMPTYPE='SFR'",
     "fields": "PROPID,MAPTAXLOT,SITUSADDR,SITUSUNITNUM,SITUSZIP,PROPCLASS,IMP_COUNT,UNITS,DEED_TYPE,INST_NUM,"
               "SALE_PRICE,SALE_DATE,DEED_DATE,ACTYEARBUILT,MAIN_SQFT,SIZESQFT"},
    # Every parcel in the county, so a deed that also covers a vacant lot or a shop is recognized.
    {"file": "county_sale_documents.csv", "url": _COUNTY, "oid": "OBJECTID_1", "license": COUNTY_LICENSE,
     "where": "SALE_PRICE>0 AND SALE_DATE>=DATE '%s'" % FIRST_SALE_DATE, "fields": "PROPID,INST_NUM"},
    {"file": "rlis_taxlots.csv", "url": _RLIS + "/Taxlots_(Public)/FeatureServer/3/query", "oid": "FID",
     "license": RLIS_LICENSE, "where": "JURIS_CITY='PORTLAND' AND LANDUSE='SFR' AND COUNTY='M'", "centroid": True,
     "fields": "PRIMACCNUM,SALEDATE,SALEPRICE"},
    {"file": "rlis_footprints.csv", "url": _RLIS + "/Building_Footprint_Database/FeatureServer/8/query", "oid": "FID",
     "license": RLIS_LICENSE, "where": "SUBAREA='City of Portland'",
     "fields": "STATE_ID,BLDG_TYPE,NUM_STORY,AVG_HEIGHT,AREA"},
]
PARCEL_COLUMNS = ("property_id", "address", "zip", "lat", "lon")


# ---------------------------------------------------------------- download

def _query(url: str, params: Dict) -> Dict:
    request = urllib.request.Request(url + "?" + urllib.parse.urlencode({**params, "f": "json"}),
                                     headers={"User-Agent": USER_AGENT})
    problem = ""
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                body = json.loads(response.read().decode("utf-8"))
            if "error" not in body:
                return body
            problem = str(body["error"])
        except (OSError, ValueError) as exc:
            problem = str(exc)
        time.sleep(2 + 3 * attempt)
    raise OSError("map service did not answer: %s" % problem)


def download_layer(layer: Dict, dest: Path) -> int:
    """Save every row of one map layer, and fail if the row count is not what the service reports."""
    expected = _query(layer["url"], {"where": layer["where"], "returnCountOnly": "true"})["count"]
    fields = layer["fields"].split(",")
    base = {"where": layer["where"], "outFields": layer["fields"], "orderByFields": layer["oid"],
            "returnGeometry": "false", "resultRecordCount": PAGE}
    if layer.get("centroid"):
        base.update({"returnCentroid": "true", "outSR": 4326})
    tmp = dest.with_suffix(".part")
    rows = 0
    with ThreadPoolExecutor(4) as pool, open(tmp, "w", newline="", encoding="utf-8") as f:
        pages = pool.map(lambda offset: _query(layer["url"], {**base, "resultOffset": offset})["features"],
                         range(0, expected, PAGE))
        writer = csv.writer(f)
        writer.writerow(fields + (["lon", "lat"] if layer.get("centroid") else []))
        for page in pages:
            for feature in page:
                values = [feature["attributes"][name] for name in fields]
                if layer.get("centroid"):
                    point = feature.get("centroid") or {}
                    values += [point.get("x"), point.get("y")]
                writer.writerow(values)
                rows += 1
    if rows != expected:
        raise OSError("%s: got %d rows, the service reports %d" % (dest.name, rows, expected))
    tmp.replace(dest)
    return rows


def download_rooms(dest: Path) -> None:
    request = urllib.request.Request(ROOMS_URL, headers={"User-Agent": USER_AGENT})
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(request, timeout=900) as response, open(tmp, "wb") as out:
        for block in iter(lambda: response.read(1024 * 1024), b""):
            out.write(block)
    tmp.replace(dest)


def download_inputs(raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    for layer in LAYERS:
        path = raw / layer["file"]
        downloaded = not path.exists()
        if downloaded:
            print("Downloading %s" % layer["file"], flush=True)
            print("  %d rows" % download_layer(layer, path))
        record_provenance(raw, path.stem, provenance_entry(path, layer["url"], "Portland house and sale source",
                                                           layer["license"], downloaded))
    path = raw / ROOMS_FILE
    downloaded = not path.exists()
    if downloaded:
        print("Downloading %s" % ROOMS_FILE, flush=True)
        download_rooms(path)
    record_provenance(raw, path.stem, provenance_entry(path, ROOMS_URL, "Bedrooms and bathrooms",
                                                       "Publisher's CC0 1.0 dedication", downloaded))


# ---------------------------------------------------------------- reading

def taxlot_key(value) -> str:
    """'1N1E34BC  -05600' (county) and '1N1E34BC  5600' (footprints) are the same lot."""
    match = re.match(r"^(\d\w\d\w\d\d\w{0,2}?)[\s-]+0*(\w+)$", str(value))
    return "%s-%s" % match.groups() if match else ""


def _number(column: pd.Series) -> pd.Series:
    return pd.to_numeric(column, errors="coerce")


def _date(ms: pd.Series) -> pd.Series:
    """The service gives milliseconds. Typing errors such as the year 2921 become missing."""
    return pd.to_datetime(_number(ms), unit="ms", errors="coerce").dt.normalize()


def read_houses(raw: Path) -> pd.DataFrame:
    """One row per Portland parcel with one house on it, found in both the county and the Metro data."""
    text = {"PROPID": str, "SITUSZIP": str, "SITUSUNITNUM": str, "PROPCLASS": str, "INST_NUM": str,
            "PRIMACCNUM": str, "SALEDATE": str}
    county = pd.read_csv(raw / "county_houses.csv", dtype=text).drop_duplicates().drop_duplicates("PROPID", keep=False)
    rlis = pd.read_csv(raw / "rlis_taxlots.csv", dtype=text).drop_duplicates("PRIMACCNUM", keep=False)
    df = county.merge(rlis, left_on="PROPID", right_on="PRIMACCNUM", how="inner", validate="one_to_one")
    df = df[df["PROPCLASS"].eq("101") & _number(df["IMP_COUNT"]).eq(1) & _number(df["UNITS"]).eq(1)
            & df["SITUSUNITNUM"].fillna("").str.strip().eq("")].copy()
    df["property_id"] = pdx.ID_PREFIX + df["PROPID"]
    df["zip"] = df["SITUSZIP"].fillna("").str[:5]
    df["lot_key"] = df["MAPTAXLOT"].map(taxlot_key)
    df["street_key"] = df["SITUSADDR"].map(pdx.street_key)
    df = df[df["zip"].str.fullmatch(r"97\d{3}") & df["lat"].between(45.40, 45.67)
            & df["lon"].between(-122.85, -122.45) & df["street_key"].ne("") & df["lot_key"].ne("")]
    # An address or a lot shared by several accounts does not identify one house.
    df = df[~df["street_key"].duplicated(keep=False) & ~df["lot_key"].duplicated(keep=False)].copy()
    df["address"] = [pdx.display_address(s, z) for s, z in zip(df["SITUSADDR"], df["zip"])]
    df["sale_date"] = _date(df["SALE_DATE"])
    df["deed_date"] = _date(df["DEED_DATE"])
    df["price_usd"] = _number(df["SALE_PRICE"])
    return df


def read_footprints(path: Path) -> pd.DataFrame:
    """The largest building on each lot."""
    fp = pd.read_csv(path, dtype={"STATE_ID": str, "BLDG_TYPE": str})
    fp["lot_key"] = fp["STATE_ID"].map(taxlot_key)
    fp = fp[fp["lot_key"].ne("")].sort_values("AREA", ascending=False, kind="stable").drop_duplicates("lot_key")
    out = pd.DataFrame({"lot_key": fp["lot_key"], "building_type": fp["BLDG_TYPE"].fillna("").str.strip()})
    for name, source in (("stories", "NUM_STORY"), ("height_ft", "AVG_HEIGHT"), ("footprint_sqft", "AREA")):
        values = _number(fp[source])
        out[name] = values.where(values > 0)  # the city writes 0 for unknown
    return out


def read_rooms(path: Path) -> pd.DataFrame:
    """Bedrooms and bathrooms per county account, only where one row claims the account."""
    r = pd.read_csv(path, dtype=str, usecols=["street", "unit", "parcel_apn", "property_type", "beds", "baths"])
    r = r[r["parcel_apn"].notna() & r["unit"].isna() & r["property_type"].eq("single_family")]
    r = r.drop_duplicates("parcel_apn", keep=False)
    beds, baths = _number(r["beds"]), _number(r["baths"])
    return pd.DataFrame({"PROPID": r["parcel_apn"], "rooms_house_number": r["street"].str.extract(r"^\s*(\d+)")[0],
                         "bedrooms": beds.where(beds.between(1, 12)), "bathrooms": baths.where(baths.between(0.5, 12))})


def house_records(raw: Path) -> Tuple[pd.DataFrame, Dict]:
    df = read_houses(raw)
    counts = {"single_house_parcels_in_city": int(len(df))}
    df = df.merge(read_footprints(raw / "rlis_footprints.csv"), on="lot_key", how="left", validate="one_to_one")
    # The county says one single-family house, and the city's building record must also say House.
    df = df[df["building_type"].eq("House")]
    counts["city_building_record_says_house"] = int(len(df))
    df = df.merge(read_rooms(raw / ROOMS_FILE), on="PROPID", how="left", validate="one_to_one")
    same_number = df["rooms_house_number"].eq(df["SITUSADDR"].str.extract(r"^\s*(\d+)")[0])
    df.loc[~same_number, list(pdx.ROOM_COLUMNS)] = np.nan
    df["living_sqft"] = _number(df["MAIN_SQFT"])
    df["lot_sqft"] = _number(df["SIZESQFT"])
    df["year_built"] = _number(df["ACTYEARBUILT"])
    df = df[df["living_sqft"].between(300, 20000) & df["lot_sqft"].gt(0)
            & df["year_built"].between(1850, date.today().year + 1)]
    counts["houses_with_living_area_lot_and_year_built"] = int(len(df))
    counts["share_with_each_optional_fact"] = {c: round(float(df[c].notna().mean()), 3) for c in pdx.OPTIONAL_COLUMNS}
    return df.reset_index(drop=True), counts


def market_sales(houses: pd.DataFrame, documents: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """Ordinary market sales of one house, with the number of rows left after each rule."""
    s = houses[houses["price_usd"].gt(0) & houses["sale_date"].ge(FIRST_SALE_DATE)]
    counts = {"recorded_sales_since_%s" % FIRST_SALE_DATE: int(len(s))}
    s = s[s["price_usd"].between(*SALE_PRICE_LIMITS)]
    counts["plausible_price"] = int(len(s))
    s = s[s["DEED_TYPE"].isin(DEED_TYPES)]
    counts["warranty_deed"] = int(len(s))
    s = s[(s["deed_date"] - s["sale_date"]).dt.days.abs().le(MAX_DEED_DAYS)]
    counts["deed_is_from_that_sale"] = int(len(s))
    parcels = documents.drop_duplicates().groupby("INST_NUM")["PROPID"].nunique()
    s = s[s["INST_NUM"].fillna("").ne("") & s["INST_NUM"].map(parcels).fillna(1).eq(1)]
    counts["deed_covers_one_parcel"] = int(len(s))
    # The record describes the house as it is today, so a house built in or after the sale year is left out.
    s = s[s["year_built"].lt(s["sale_date"].dt.year)]
    counts["built_before_the_sale_year"] = int(len(s))
    same_month = s["SALEDATE"].eq(s["sale_date"].dt.strftime("%Y%m"))
    agrees = _number(s["SALEPRICE"]).eq(s["price_usd"])
    s = s[~same_month | agrees]
    counts["metro_price_does_not_contradict"] = int(len(s))
    counts["of_which_metro_confirms_month_and_price"] = int((same_month & agrees).sum())
    counts["sales_by_year"] = {str(y): int(n) for y, n in s["sale_date"].dt.year.value_counts().sort_index().items()}
    return s, counts


def sale_table(sales: pd.DataFrame) -> pd.DataFrame:
    out = sales.assign(city_id=pdx.CITY, property_type="detached_single_family",
                       record_date=sales["sale_date"].dt.strftime("%Y-%m-%d"), target_type="sale", currency="USD",
                       price_unit="total", price_basis="completed_transaction", source=SOURCE, synthetic=False)
    columns = [*PARCEL_COLUMNS, "city_id", "property_type", "record_date", "target_type", "price_usd", "currency",
               "price_unit", "price_basis", "source", "synthetic", *pdx.FEATURE_COLUMNS]
    return out[columns].sort_values(["record_date", "property_id"]).reset_index(drop=True)


def build_records(raw: Path, processed: Path) -> Dict:
    houses, counts = house_records(raw)
    documents = pd.read_csv(raw / "county_sale_documents.csv", dtype=str).dropna(subset=["INST_NUM"])
    sales, sale_counts = market_sales(houses, documents)
    counts.update(sale_counts)
    sales = sale_table(sales)
    checks, _ = validate_records(sales, city_ids=[pdx.CITY])
    if has_blocking_problem(checks):
        raise ValueError("Portland sales failed record validation: %s" % checks)
    processed.mkdir(parents=True, exist_ok=True)
    houses[list(PARCEL_COLUMNS)].to_csv(processed / "portland_parcels.csv", index=False)
    houses[["property_id", *pdx.FEATURE_COLUMNS]].to_csv(processed / "portland_house_features.csv", index=False)
    sales.to_csv(processed / "portland_sales.csv", index=False)
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Portland house records and sales.")
    parser.add_argument("--download", action="store_true", help="Fetch missing public source files first.")
    args = parser.parse_args()
    raw = RAW_DIR / pdx.CITY
    if args.download:
        download_inputs(raw)
    counts = build_records(raw, PROCESSED_DIR)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "portland_data.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
