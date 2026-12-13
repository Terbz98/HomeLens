"""King County cities served by the ZIP-relative model: a matched house gets its own price, anything else falls
back to the area-level figure, and nothing changes when the model file is missing. SYNTHETIC models only."""
import math

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.estimator import Estimator
from backend.app.main import create_app
from backend.tests.conftest import Constant, estimate_body
from core import furniture, house_features
from core import zip_relative as zrel
from core.imagery import NoImageryProvider
from core.paths import FIXTURES_DIR

ZIP_VALUE = 622_296.0      # 98004 in data/fixtures/synthetic_zip_values.csv
RATIO = 1.25
HOUSE = {"lat": 47.6181, "lng": -122.2051}
ADDRESS = "100 Test Ave Ne, Bellevue, WA 98004"
RECORD = {"living_sqft": 2400, "grade": 8, "year_built": 1985, "year_renovated": 0, "condition": 3, "bedrooms": 4,
          "bathrooms": 2.5, "stories": 2, "basement_sqft": 0, "buildings_on_parcel": 1, "lot_sqft": 9000,
          "view_score": 0, "waterfront": 0}


def _bundle(path):
    joblib.dump({
        "manifest": {"synthetic_training_data": False, "model_version": "test",
                     "data_period": {"area_sale_month": "2026-01", "area_rent_month": "2026-01"}},
        "area_sale": Constant(700_000), "area_rent": Constant(3_000),
    }, path / "bundle.joblib")


def _artifact(**changes):
    houses = pd.DataFrame([{**RECORD, "zip": "98004", "city_id": "bellevue", "rel_log_living_sqft": 0.1},
                           {**RECORD, "grade": float("nan"), "zip": "98004", "city_id": "bellevue",
                            "rel_log_living_sqft": 0.1}],
                          index=pd.Index(["0000000001", "0000000002"], name="property_id"))
    parcels = pd.DataFrame([{"property_id": "0000000001", "address": ADDRESS, "zip": "98004",
                             "lat": HOUSE["lat"], "lon": HOUSE["lng"]},
                            {"property_id": "0000000002", "address": "200 Test Ave Ne, Bellevue, WA 98004",
                             "zip": "98004", "lat": HOUSE["lat"] + 0.002, "lon": HOUSE["lng"]}])
    city = {"id": "bellevue", "name": "Bellevue", "state": "WA", "model": zrel.MODEL_KIND, "per_house_sales": False,
            "role": "tuning", "test_sales": 400, "test_mae_usd": 300_000.0, "zillow_mae_usd": 500_000.0,
            "measured_coverage_on_test": 0.72}
    out = {
        "regressor": Constant(math.log(RATIO)), "feature_cols": ["rel_log_living_sqft", zrel.ZIP_LEVEL],
        "model_version": "test-zip-relative", "input_set": "test", "neighbors_k": 50,
        "interval": {"method": "split conformal on relative error", "target_coverage": 0.8,
                     "relative_half_width": 0.2, "n_calibration": 1000},
        "final_test_coverage": 0.815, "tuning_cities": ["Bellevue", "Kent", "Renton"], "cities": [city],
        "zip_cities": {"98004": "bellevue"}, "zip_values": {"98004": {"zhvi_usd": ZIP_VALUE, "month": "2026-01"}},
        "houses": houses, "parcels": parcels, "synthetic_training_data": False,
    }
    out.update(changes)
    return out


@pytest.fixture()
def model_dir(tmp_path):
    _bundle(tmp_path)
    return tmp_path


def _app(model_dir, geocoder):
    settings = Settings(model_dir=model_dir, zip_table_path=FIXTURES_DIR / "synthetic_zip_values.csv",
                        parcels_path=None, house_features_path=None, requests_per_minute=1000)
    return TestClient(create_app(settings=settings, geocoder=geocoder))


def test_matched_house_gets_the_zip_relative_price(model_dir, geocoder):
    joblib.dump(_artifact(), model_dir / zrel.ARTIFACT_FILE)
    with _app(model_dir, geocoder) as app:
        cities = {c["id"]: c for c in app.get("/cities").json()["cities"]}
        assert cities["bellevue"]["sale_basis"] == "per_house_model"
        assert not cities["bellevue"]["photo_model_served"]

        found = app.post("/resolve", json={"lat": HOUSE["lat"], "lng": HOUSE["lng"], "address": ADDRESS}).json()
        candidate = found["candidates"][0]
        assert (candidate["property_id"], candidate["city_id"], candidate["supported"]) == ("0000000001", "bellevue", True)

        result = app.post("/estimate", json=estimate_body(HOUSE, address=ADDRESS, property_id="0000000001")).json()
        buy = result["estimates"][0]
        expected = int(round(ZIP_VALUE * RATIO / 1000) * 1000)
        assert result["status"] == "estimate_ready" and result["prediction_mode"] == "location_plus_house_record"
        assert (buy["amount_usd"], buy["basis"]) == (expected, "per_house_model")
        assert buy["interval"]["low_usd"] == int(round(expected * 0.8 / 1000) * 1000)
        assert buy["interval"]["measured_coverage"] == 0.72
        assert "trained on Seattle sales" in buy["explanation"] and "25% above" in buy["explanation"]
        assert "Bellevue, Kent and Renton" in buy["interval_note"] and "not a fully independent" in buy["interval_note"]
        assert result["estimates"][2]["basis"] == "derived_house_estimate"
        assert result["image"]["status"] == "no_photo_model"
        assert buy["typical_miss_percent"] is None    # no figure was measured for a borrowed Seattle model


def test_unmatched_or_incomplete_house_falls_back_to_the_area_figure(model_dir, geocoder):
    joblib.dump(_artifact(), model_dir / zrel.ARTIFACT_FILE)
    with _app(model_dir, geocoder) as app:
        for property_id in (None, "0000000002", "9999999999"):
            result = app.post("/estimate", json=estimate_body(HOUSE, address=ADDRESS, property_id=property_id)).json()
            assert result["property"]["city_id"] == "bellevue"
            assert result["prediction_mode"] == "location_only"
            assert result["estimates"][0]["basis"] == "area_level_model"
            assert result["estimates"][0]["amount_usd"] == 700_000
            assert "complete King County record" in result["estimates"][0]["interval_note"]
        # A ZIP that no supported city claims stays unsupported (Redmond is not in this artifact).
        redmond = app.post("/estimate", json=estimate_body({"lat": 47.681, "lng": -122.121},
                                                           address="1 A St, Redmond, WA 98052")).json()
        assert redmond["status"] == "unsupported_location" and "Bellevue" in redmond["message"]


def test_without_the_model_file_bellevue_stays_unsupported(model_dir, geocoder):
    with _app(model_dir, geocoder) as app:
        result = app.post("/estimate", json=estimate_body(HOUSE, address=ADDRESS, property_id="0000000001")).json()
        assert result["status"] == "unsupported_location"
        assert "bellevue" not in {c["id"] for c in app.get("/cities").json()["cities"]}


def test_a_synthetic_or_demo_artifact_is_never_served(model_dir):
    joblib.dump(_artifact(synthetic_training_data=True), model_dir / zrel.ARTIFACT_FILE)
    with pytest.raises(ValueError):
        Estimator.from_dir(model_dir, NoImageryProvider(), furniture.load_package(), demo=False)


def test_core_prediction_needs_a_complete_record_and_a_zip_value():
    artifact = _artifact()
    assert zrel.predict(artifact, "0000000001")["price"] == pytest.approx(ZIP_VALUE * RATIO)
    assert zrel.predict(artifact, "0000000002") is None
    assert zrel.predict(artifact, None) is None
    assert zrel.predict(_artifact(zip_values={}), "0000000001") is None
    assert set(house_features.FEATURE_COLUMNS) <= set(artifact["houses"].columns)
