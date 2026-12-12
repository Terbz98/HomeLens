"""Neighbourhood facts for each Seattle house: do they lower the error? Not used by the app.

Usage:
    python -m pipeline.neighbourhood_experiment download   # school zones and test results (small)
    python -m pipeline.neighbourhood_experiment run        # build the facts, score them, write the report

Needs data/raw/osm/washington-latest-free.gpkg.zip, the OpenStreetMap extract for Washington from
download.geofabrik.de (747 MB, ODbL), downloaded by hand once.

1. Amenities (OpenStreetMap): how many places to eat, grocery stores, parks, transit stops and schools
   are within 500 m and 1 km of the house, how far the nearest park, transit stop, rail station and
   grocery store are, and how far downtown is.
2. School quality: the house's assigned elementary, middle and high school (Seattle Public Schools
   attendance areas 2025-26) and the share of each school's students who met the state standard in
   English and maths in 2024-25 (OSPI Report Card, data.wa.gov).

The served Seattle house-record model is trained again with these extra columns, on the same sales and
the same date-ordered split, and its test errors are compared row by row with the served model
(pipeline.train.compare_errors). Writes reports/neighbourhood_experiment.json and
docs/neighbourhood_experiment.md.

Simplification, stated in the report: the amenities are today's map and the school data is one recent
year, used for sales back to 2015.
"""
import json
import re
import sqlite3
import sys
import zipfile
from typing import Dict, List

import httpx
import numpy as np
import pandas as pd
import shapely
import shapely.geometry
from sklearn.neighbors import BallTree

from core.paths import RAW_DIR, REPORTS_DIR, ROOT
from pipeline import train

OSM_ZIP = RAW_DIR / "osm" / "washington-latest-free.gpkg.zip"
SCHOOL_DIR = RAW_DIR / "schools"
SPS_URL = ("https://services2.arcgis.com/I7NQBinfvOmxQbXs/arcgis/rest/services/sps_attendance_area_%s_2025_2026/"
           "FeatureServer/0/query?where=1%%3D1&outFields=*&outSR=4326&f=geojson")
SCORES_URL = ("https://data.wa.gov/resource/h5d9-vgwi.json?$where=districtname like 'Seattle%' AND "
              "organizationlevel='School' AND studentgroup='All Students' AND gradelevel='All Grades'&$limit=5000")
SEATTLE_BOX = (47.45, -122.47, 47.78, -122.20)          # south, west, north, east, with a margin
DOWNTOWN = (47.6062, -122.3321)
EARTH_RADIUS_M = 6371000.0

# OpenStreetMap feature classes (Geofabrik "fclass") in each group.
GROUPS = {
    "food": {"restaurant", "cafe", "fast_food", "pub", "bar", "food_court"},
    "grocery": {"supermarket", "convenience", "greengrocer", "bakery"},
    "park": {"park", "playground", "dog_park"},
    "transit": {"bus_stop", "tram_stop", "railway_station", "ferry_terminal"},
    "school": {"school", "kindergarten"},
}
COUNT_RADII_M = (500, 1000)
NEAREST = ("park", "transit", "grocery")
AMENITY_COLUMNS = (["%s_within_%dm" % (g, r) for g in GROUPS for r in COUNT_RADII_M]
                   + ["metres_to_%s" % g for g in NEAREST] + ["metres_to_rail_station", "metres_to_downtown"])
SCHOOL_COLUMNS = ["elementary_met_standard", "middle_met_standard", "high_met_standard"]
LEVEL_WORDS = {"ES": ("elementary", "k-8", "k-5", "international school"), "MS": ("middle", "k-8"), "HS": ("high",)}
ZONE_FIELD = {"ES": "es_zone", "MS": "ms_zone", "HS": "hs_zone"}
# Zone names on the boundary map that differ from the school's official name.
ALIAS = {"mlk jr.": "martin luther king", "west seattle elem": "west seattle", "ingraham int'l": "ingraham"}


# ------------------------------------------------------------------ download (schools)

def download() -> int:
    SCHOOL_DIR.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=120.0) as client:
        for level in ZONE_FIELD:
            resp = client.get(SPS_URL % level)
            resp.raise_for_status()
            (SCHOOL_DIR / ("sps_%s_2025_2026.geojson" % level)).write_bytes(resp.content)
        resp = client.get(SCORES_URL)
        resp.raise_for_status()
        (SCHOOL_DIR / "wa_scores_2024_25.json").write_bytes(resp.content)
    print("saved to %s" % SCHOOL_DIR)
    return 0


# ------------------------------------------------------------------ amenities

def gpkg_point(blob: bytes):
    """(lon, lat) of a GeoPackage geometry: a point, or the centre of a line or area."""
    flags = blob[3]
    envelope = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(flags >> 1) & 7]
    geom = shapely.from_wkb(blob[8 + envelope:])
    if geom.geom_type != "Point":
        geom = geom.centroid
    return geom.x, geom.y


def osm_places() -> pd.DataFrame:
    """Every OpenStreetMap place in the Seattle box with a class from GROUPS: group, fclass, lat, lon."""
    wanted = set().union(*GROUPS.values())
    group_of = {c: g for g, classes in GROUPS.items() for c in classes}
    south, west, north, east = SEATTLE_BOX
    rows = []
    with zipfile.ZipFile(OSM_ZIP) as z:
        name = next(n for n in z.namelist() if n.endswith(".gpkg"))
        path = OSM_ZIP.parent / name
        if not path.exists():
            z.extract(name, OSM_ZIP.parent)
    con = sqlite3.connect(str(path))
    tables = [t for (t,) in con.execute("SELECT table_name FROM gpkg_contents WHERE data_type = 'features'")]
    for table in tables:
        columns = [c[1] for c in con.execute("PRAGMA table_info(%s)" % table)]
        if "fclass" not in columns:
            continue
        geom_col = next(c for (c,) in con.execute(
            "SELECT column_name FROM gpkg_geometry_columns WHERE table_name = ?", (table,)))
        marks = ",".join("?" * len(wanted))
        query = "SELECT fclass, %s FROM %s WHERE fclass IN (%s)" % (geom_col, table, marks)
        for fclass, blob in con.execute(query, sorted(wanted)):     # the file has no spatial index
            if not blob:
                continue
            lon, lat = gpkg_point(blob)
            if south <= lat <= north and west <= lon <= east:
                rows.append((group_of[fclass], fclass, lat, lon))
    con.close()
    places = pd.DataFrame(rows, columns=["group", "fclass", "lat", "lon"]).drop_duplicates()
    print("OpenStreetMap places in the Seattle box:", places["group"].value_counts().to_dict())
    return places


def amenity_features(lat: np.ndarray, lon: np.ndarray, places: pd.DataFrame) -> pd.DataFrame:
    houses = np.radians(np.column_stack([lat, lon]))
    out = {}
    for group in GROUPS:
        pts = places.loc[places["group"] == group, ["lat", "lon"]].to_numpy()
        tree = BallTree(np.radians(pts), metric="haversine")
        for r in COUNT_RADII_M:
            out["%s_within_%dm" % (group, r)] = tree.query_radius(houses, r / EARTH_RADIUS_M, count_only=True)
        if group in NEAREST:
            out["metres_to_%s" % group] = tree.query(houses, k=1)[0][:, 0] * EARTH_RADIUS_M
    rail = places.loc[places["fclass"] == "railway_station", ["lat", "lon"]].to_numpy()
    out["metres_to_rail_station"] = BallTree(np.radians(rail), metric="haversine").query(houses, k=1)[0][:, 0] * EARTH_RADIUS_M
    out["metres_to_downtown"] = BallTree(np.radians([DOWNTOWN]), metric="haversine").query(houses, k=1)[0][:, 0] * EARTH_RADIUS_M
    return pd.DataFrame(out)[AMENITY_COLUMNS]


# ------------------------------------------------------------------ schools

def words(s: str) -> List[str]:
    return re.sub(r"[^a-z0-9 ]", " ", s.lower().replace("int'l", "international")).split()


def school_scores() -> Dict[str, float]:
    """Official school name -> share of students meeting the standard, averaged over English and maths."""
    by_school: Dict[str, Dict[str, float]] = {}
    for r in json.loads((SCHOOL_DIR / "wa_scores_2024_25.json").read_text()):
        if r.get("testadministration") != "SBAC" or r.get("testsubject") not in ("ELA", "Math"):
            continue
        try:
            share = float(r["percentlevel3"]) + float(r["percentlevel4"])
        except (KeyError, TypeError, ValueError):
            continue                                 # suppressed for small groups
        by_school.setdefault(r["schoolname"], {})[r["testsubject"]] = share
    return {n: (v["ELA"] + v["Math"]) / 2 for n, v in by_school.items() if len(v) == 2}


def match_school(zone: str, level: str, names) -> str:
    """The one school of this level whose official name contains every word of the zone name, else ''."""
    z = [w for w in words(ALIAS.get(zone.lower(), zone)) if w not in ("hs", "es", "ms")]
    hits = [n for n in names if any(t in n.lower() for t in LEVEL_WORDS[level]) and all(w in words(n) for w in z)]
    return hits[0] if len(hits) == 1 else ""


def school_features(lat: np.ndarray, lon: np.ndarray) -> (pd.DataFrame, Dict):
    scores = school_scores()
    out, matched = {}, {}
    for level, column in zip(ZONE_FIELD, SCHOOL_COLUMNS):
        zones = json.loads((SCHOOL_DIR / ("sps_%s_2025_2026.geojson" % level)).read_text())["features"]
        value = np.full(len(lat), np.nan)
        ok = 0
        for f in zones:
            props = {k.lower(): v for k, v in f["properties"].items()}
            school = match_school(str(props[ZONE_FIELD[level]]), level, scores)
            if not school:
                continue
            ok += 1
            shape = shapely.geometry.shape(f["geometry"])
            value[shapely.contains_xy(shape, lon, lat)] = scores[school]
        out[column] = value
        matched[level] = "%d of %d zones" % (ok, len(zones))
    return pd.DataFrame(out), matched


# ------------------------------------------------------------------ scoring

def add_columns(df: pd.DataFrame, places: pd.DataFrame) -> pd.DataFrame:
    lat, lon = df["lat"].to_numpy(float), df["lon"].to_numpy(float)
    schools, _ = school_features(lat, lon)
    extra = pd.concat([amenity_features(lat, lon, places), schools], axis=1)
    return pd.concat([df.reset_index(drop=True), extra], axis=1)


def render(report: Dict) -> str:
    def money(v):
        return "${:,.0f}".format(v)

    def change(v):
        return "%s lower" % money(v) if v >= 0 else "%s higher" % money(-v)

    lines = ["# Neighbourhood facts experiment", "",
             "Built by `python -m pipeline.neighbourhood_experiment run`. Not used by the app. Seattle only, on the",
             "same %d test sales as the served house-record model." % report["test_sales"], "",
             "- Amenities: OpenStreetMap places within 500 m and 1 km (places to eat, grocery stores, parks, transit",
             "  stops, schools), distance to the nearest park, transit stop, rail station and grocery store, and to",
             "  downtown. %s places in the Seattle area." % "{:,}".format(report["osm_places"]),
             "- School quality: share of students meeting the state standard (English and maths, 2024-25) at the",
             "  house's assigned elementary, middle and high school (Seattle Public Schools 2025-26 attendance",
             "  areas). Zones matched to a school: %s." % ", ".join("%s %s" % kv for kv in report["zones_matched"].items()),
             "", "| Model | Test error | Typical miss | Change against the served model (95% range) | Result |",
             "|---|---:|---:|---|---|",
             "| Served house-record model | %s | %.1f%% | | |" % (money(report["served"]["mae"]),
                                                              report["served"]["median_percent_error"])]
    for name, r in report["variants"].items():
        c = r["comparison"]
        lines.append("| + %s | %s | %.1f%% | %s (%s to %s) | %s |" % (
            name, money(r["errors"]["mae"]), r["errors"]["median_percent_error"], change(c["mae_lowered_by_usd"]),
            change(c["range_95_usd"][0]), change(c["range_95_usd"][1]), c["verdict"]))
    lines += ["", "Each model was chosen on the validation sales as usual. The amenities are today's map and the",
              "school data is one recent year, used for sales back to 2015; a place or a school's results may",
              "have been different at the time of an older sale.", ""]
    return "\n".join(lines)


def run() -> int:
    inputs = train.load_inputs(False)
    sales, columns, older, _ = train.house_training_inputs(inputs, False)
    places = osm_places()
    sales, older = add_columns(sales, places), add_columns(older, places)
    _, matched = school_features(np.array([47.6]), np.array([-122.3]))
    variants = {"amenities": AMENITY_COLUMNS, "school quality": SCHOOL_COLUMNS,
                "amenities and school quality": AMENITY_COLUMNS + SCHOOL_COLUMNS}
    print("Training the served house-record model")
    bundle, _ = train.train_sale_model(sales, inputs["history"], columns, extra_train=older)
    ev = bundle["_eval"]
    y = ev["y"][ev["masks"]["test"]]
    served = ev["test_predictions"]["house_model"]
    report = {"test_sales": int(len(y)), "osm_places": int(len(places)), "zones_matched": matched,
              "served": {"mae": round(float(np.mean(np.abs(served - y))), 2),
                         "median_percent_error": round(float(100 * np.median(np.abs(served - y) / y)), 2)},
              "variants": {}}
    for name, extra in variants.items():
        print("Training with %s" % name)
        b, _ = train.train_sale_model(sales, inputs["history"], tuple(columns) + tuple(extra), extra_train=older)
        e = b["_eval"]
        assert np.array_equal(e["y"][e["masks"]["test"]], y), "test sales differ"
        pred = e["test_predictions"]["house_model"]
        report["variants"][name] = {
            "errors": {"mae": round(float(np.mean(np.abs(pred - y))), 2),
                       "median_percent_error": round(float(100 * np.median(np.abs(pred - y) / y)), 2)},
            "comparison": train.compare_errors(y, served, pred)}
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "neighbourhood_experiment.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (ROOT / "docs" / "neighbourhood_experiment.md").write_text(render(report), encoding="utf-8")
    print(render(report))
    return 0


def main() -> int:
    if len(sys.argv) == 2 and sys.argv[1] in ("download", "run"):
        return download() if sys.argv[1] == "download" else run()
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main())
