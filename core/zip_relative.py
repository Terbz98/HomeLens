"""Serving the ZIP-relative model in King County cities outside Seattle.

The model (pipeline/train_zip_relative.py) is trained on Seattle sales only. It predicts how much more or less
a house is worth than the typical house in its ZIP code, from the county house record, and turns that into a
price with the ZIP's Zillow value:

    price = Zillow value of the ZIP * exp(predicted log ratio)

pipeline/king_county_serving.py builds models/real/king_county_cities.joblib: the model, every single-family
house in the supported cities with its comparisons against the typical house of its ZIP and its nearest
neighbours already worked out, the latest Zillow ZIP values, and the measured accuracy per city.
"""
import math
from typing import Dict, Optional

import numpy as np

from core import house_features

ARTIFACT_FILE = "king_county_cities.joblib"
# Preferred when present: one model trained on King County's own sales (pipeline/train_king_county_local.py).
LOCAL_ARTIFACT_FILE = "king_county_local.joblib"
MODEL_KIND = "zip_relative"
ZIP_LEVEL = "log_zip_value"


def is_zip_relative_city(city: Optional[Dict]) -> bool:
    return bool(city) and city.get("model") == MODEL_KIND


def house(artifact: Dict, property_id: Optional[str]) -> Optional[Dict]:
    """The stored row of one house, or None when it is not a supported house with a complete record."""
    table = artifact["houses"]
    if not property_id or property_id not in table.index:
        return None
    record = house_features.lookup(table, property_id)
    if record is None:
        return None
    row = table.loc[property_id]
    return {"record": record, "row": row, "zip": str(row["zip"]), "city_id": str(row["city_id"])}


def predict(artifact: Dict, property_id: Optional[str]) -> Optional[Dict]:
    """Price of one house, with what it was made from. None when any input is missing or unusable."""
    found = house(artifact, property_id)
    if found is None:
        return None
    local = artifact.get("local")
    if local is not None:
        # The King County model: location, month, house record and previous sale, like the Seattle model.
        row = [float(found["row"]["lat"]), float(found["row"]["lon"]), local["time_index"]]
        row += [float(found["row"][c]) for c in local["feature_cols"]]
        price = float(local["model"].predict(np.array([row], dtype=float))[0])
        if not math.isfinite(price):
            return None
        return {**found, "kind": "local", "price": price}
    zip_value = artifact["zip_values"].get(found["zip"])
    if not zip_value or not (zip_value["zhvi_usd"] > 0):
        return None
    x = [math.log(zip_value["zhvi_usd"]) if c == ZIP_LEVEL else float(found["row"][c]) for c in artifact["feature_cols"]]
    log_ratio = float(artifact["regressor"].predict(np.array([x], dtype=float))[0])
    if not math.isfinite(log_ratio):
        return None
    return {**found, "log_ratio": log_ratio, "price": zip_value["zhvi_usd"] * math.exp(log_ratio),
            "zip_value": zip_value["zhvi_usd"], "zip_month": zip_value["month"]}
