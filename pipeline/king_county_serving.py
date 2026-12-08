"""Package the ZIP-relative model so the app can price houses in other King County cities.

Usage (after pipeline.king_county_cities and pipeline.train_zip_relative):
    python -m pipeline.king_county_serving

The cities are the ones the model was evaluated on (reports/zip_relative_evaluation.json). For every
single-family house in them it works out, once, the same comparisons the model was evaluated with: against
the typical house of its ZIP and against its nearest neighbouring houses, both from the county records of
those cities. The latest Zillow ZIP values come from data/processed/zip_values.csv, so rerun this after the
data is refreshed.

Output: models/real/king_county_cities.joblib (read by the backend, see core/zip_relative.py).
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import joblib
import pandas as pd

from core import house_features
from core import zip_relative as zrel
from core.paths import PROCESSED_DIR, REAL_MODEL_DIR, REPORTS_DIR
from pipeline import train_zip_relative as zr

STATE = "WA"


def houses_table(parcels: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Every house with a complete record and a typical house for its ZIP, with the model's comparisons."""
    parcels = parcels.drop_duplicates("property_id").copy()
    parcels["zip"] = parcels["zip"].astype(str).str.zfill(5)
    df = parcels.merge(features, left_on="property_id", right_index=True, how="inner")
    df = df.dropna(subset=house_features.FEATURE_COLUMNS)
    df = df[df["living_sqft"] > 0]
    df = zr.add_relative_features(df, zr.zip_typical_houses(features, parcels))
    df = zr.add_neighbor_features(df, features, parcels)
    return df.set_index("property_id")


def city_list(parcels: pd.DataFrame, report: Dict, interval: Dict) -> List[Dict]:
    """One entry per city, with the accuracy measured for it."""
    chosen = "zip_relative_" + report["selection"]["input_set_chosen_on_tuning_cities"]
    names = dict(zip(parcels["city_id"], parcels["city"]))
    out = []
    for city_id, name in sorted(names.items()):
        measured = report["cities"].get(name)
        if measured is None:
            continue
        rows = measured["test_rows"]
        out.append({
            "id": city_id, "name": name, "state": STATE, "model": zrel.MODEL_KIND, "per_house_sales": False,
            "role": measured["role"],
            "test_sales": rows[chosen]["n"],
            "test_mae_usd": rows[chosen]["mae"],
            "zillow_mae_usd": rows["zillow_zip_value"]["mae"],
            "measured_coverage_on_test": measured["interval_coverage_on_test_rows"]["tuning_cities"],
        })
    return out


def zip_cities(parcels: pd.DataFrame) -> Dict[str, str]:
    """The city most of a ZIP's houses are in. Used only when no house is matched."""
    counts = parcels.groupby([parcels["zip"].astype(str).str.zfill(5), "city_id"]).size().reset_index(name="n")
    top = counts.sort_values("n", ascending=False).drop_duplicates("zip")
    return dict(zip(top["zip"], top["city_id"]))


def build(parcels: pd.DataFrame, features: pd.DataFrame, zip_table: pd.DataFrame, model_artifact: Dict,
          report: Dict) -> Dict:
    cities = city_list(parcels, report, model_artifact["interval"])
    keep = {c["id"] for c in cities}
    parcels = parcels[parcels["city_id"].isin(keep)]
    table = houses_table(parcels, features)
    zips = zip_table.assign(zip=zip_table["zip"].astype(str).str.zfill(5))
    zips = zips[zips["zip"].isin(set(table["zip"])) & (zips["zhvi_usd"] > 0)]
    model = model_artifact["model"]
    columns = list(dict.fromkeys(list(house_features.FEATURE_COLUMNS) + ["zip", "city_id"]
                                 + [c for c in model.feature_cols if c != zrel.ZIP_LEVEL]))
    return {
        "regressor": model.regressor,
        "feature_cols": list(model.feature_cols),
        "model_version": model_artifact["model_version"],
        "input_set": model_artifact["input_set"],
        "neighbors_k": model_artifact["neighbors_k"],
        "interval": model_artifact["interval"],
        "final_test_coverage": report["all_final_test_cities_interval_coverage"]["tuning_cities"],
        "tuning_cities": list(report["tuning_cities"]),
        "cities": cities,
        "zip_cities": zip_cities(parcels),
        "zip_values": {z: {"zhvi_usd": float(v), "month": str(m)}
                       for z, v, m in zip(zips["zip"], zips["zhvi_usd"], zips["zhvi_month"])},
        "houses": table[columns],
        "parcels": table.reset_index()[["property_id", "address", "zip", "lat", "lon"]],
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "synthetic_training_data": False,
    }


def main(processed: Path = PROCESSED_DIR, model_dir: Path = REAL_MODEL_DIR, reports: Path = REPORTS_DIR) -> int:
    parcels = pd.read_csv(processed / "test_city_parcels.csv", dtype={"zip": str, "property_id": str})
    features = house_features.load_table(processed / "test_city_house_features.csv")
    zip_table = pd.read_csv(processed / "zip_values.csv", dtype={"zip": str})
    artifact = build(parcels, features, zip_table, joblib.load(model_dir / "zip_relative.joblib"),
                     json.loads((reports / "zip_relative_evaluation.json").read_text(encoding="utf-8")))
    joblib.dump(artifact, model_dir / zrel.ARTIFACT_FILE, compress=3)
    print("Saved %s: %d houses in %s." % (model_dir / zrel.ARTIFACT_FILE, len(artifact["houses"]),
                                          ", ".join(c["name"] for c in artifact["cities"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
