"""Portland houses get their own price when matched, and everything else stays as it was."""
import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.portland import PortlandEstimator, create_portland_app
from backend.tests.conftest import SEATTLE_HOUSE, Constant, estimate_body
from core import portland as pdx
from core.paths import FIXTURES_DIR

COORDS = {"lat": 45.5150, "lng": -122.6000}
ADDRESSES = ["100 SE Test Ave, Portland, OR 97215", "100 SE Other Ave, Portland, OR 97215"]
IDS = ["pdx-R000001", "pdx-R000002"]


class ByLivingArea:
    """A stand-in house model: $300 per square foot of living area."""

    def predict(self, X):
        return 300.0 * np.asarray(X, dtype=float)[:, 3]


@pytest.fixture()
def settings(tmp_path):
    joblib.dump({
        "manifest": {"synthetic_training_data": False, "model_version": "test",
                     "data_period": {"area_sale_month": "2026-01", "area_rent_month": "2026-01"}},
        "area_sale": Constant(500_000), "area_rent": Constant(2_500),
    }, tmp_path / "bundle.joblib")
    parcels = pd.DataFrame({"property_id": IDS, "address": ADDRESSES, "zip": "97215",
                            "lat": [COORDS["lat"], COORDS["lat"] + 0.0003], "lon": COORDS["lng"]})
    features = pd.DataFrame(
        [[2000, 5000, 1925, 3, 2, 2, 20, 1100], [np.nan, 5000, 1925, 3, 2, 2, 20, 1100]],
        columns=pdx.FEATURE_COLUMNS, index=pd.Index(IDS, name="property_id"))
    features.loc[IDS[0], "bedrooms"] = np.nan  # an optional fact may be missing
    joblib.dump({
        "house": {"model": ByLivingArea(), "feature_cols": list(pdx.FEATURE_COLUMNS), "time_index": 79.0,
                  "interval": {"relative_half_width": 0.2, "target_coverage": 0.8, "measured_coverage_on_test": 0.75,
                               "method": "test"}},
        "features": features, "parcels": parcels, "price_source": "Test sales", "sales_from": "2019-01-01",
        "sales_to": "2026-08-18", "synthetic_training_data": False,
    }, tmp_path / "portland.joblib")
    return Settings(model_dir=tmp_path, zip_table_path=FIXTURES_DIR / "synthetic_zip_values.csv",
                    parcels_path=None, house_features_path=None, requests_per_minute=1000)


@pytest.fixture()
def app(settings, geocoder):
    with TestClient(create_portland_app(settings, geocoder)) as client:
        yield client


def cards(response):
    return {c["key"]: c for c in response["estimates"]}


def test_matched_house_gets_its_own_price(app):
    found = app.post("/resolve", json={"address": "100 Southeast Test Avenue, Portland, OR 97215", **COORDS}).json()
    assert found["status"] == "ok"
    house = found["candidates"][0]
    assert house["property_id"] == IDS[0] and house["match"] == "parcel"

    body = estimate_body({"lat": house["lat"], "lng": house["lng"]}, address=house["address"],
                         property_id=house["property_id"])
    result = app.post("/estimate", json=body).json()
    card = cards(result)
    assert result["status"] == "estimate_ready"
    assert result["prediction_mode"] == "location_plus_house_record"
    assert card["buy_unfurnished"]["amount_usd"] == 600_000          # not the $500,000 area average
    assert card["buy_unfurnished"]["basis"] == "per_house_model"
    assert card["buy_unfurnished"]["interval"]["low_usd"] == 480_000
    assert "2,000 sq ft" in card["buy_unfurnished"]["explanation"]
    assert "bedroom" not in card["buy_unfurnished"]["explanation"]
    assert card["buy_furnished"]["amount_usd"] > 600_000
    assert card["rent_unfurnished"]["amount_usd"] == 3_000           # 600,000 * 2,500 / 500,000
    assert card["rent_unfurnished"]["basis"] == "derived_house_estimate"
    assert card["rent_furnished"]["amount_usd"] > 3_000
    assert result["image"]["status"] == "no_photo_model"
    text = " ".join(result["limitations"] + result["attributions"])
    assert "area-level figure" not in text and "King County" not in text


def test_each_price_group_gets_its_own_range_width():
    spec = {"relative_half_width": 0.2, "target_coverage": 0.8, "measured_coverage_on_test": 0.78, "method": "test",
            "price_groups": [{"up_to_usd": 500_000, "relative_half_width": 0.1},
                             {"up_to_usd": None, "relative_half_width": 0.3}]}
    assert PortlandEstimator._range_for(400_000, spec)["relative_half_width"] == 0.1
    assert PortlandEstimator._range_for(500_000, spec)["relative_half_width"] == 0.1
    assert PortlandEstimator._range_for(900_000, spec)["relative_half_width"] == 0.3
    plain = {k: v for k, v in spec.items() if k != "price_groups"}
    assert PortlandEstimator._range_for(900_000, plain) is plain


@pytest.mark.parametrize("changes", [
    {"property_id": None},                                        # no house matched
    {"property_id": IDS[1], "lat": COORDS["lat"] + 0.0003},       # its record has no living area
    {"property_id": IDS[0], "lat": COORDS["lat"] + 0.0003},       # id and position are different houses
    {"property_id": "pdx-R999999"},                               # unknown house
])
def test_without_a_usable_record_the_area_estimate_is_kept(app, changes):
    result = app.post("/estimate", json={**estimate_body(COORDS), **changes}).json()
    card = cards(result)["buy_unfurnished"]
    assert result["prediction_mode"] == "location_only"
    assert card["basis"] == "area_level_model" and card["amount_usd"] == 500_000
    assert "house record" in card["interval_note"]


def test_the_whole_street_name_must_match(app):
    found = app.post("/resolve", json={"address": "100 NE Test Ave, Portland, OR 97215", **COORDS}).json()
    assert found["status"] == "needs_confirmation"  # offers the nearest houses instead of guessing
    assert {c["property_id"] for c in found["candidates"]} == set(IDS)
    unit = app.post("/resolve", json={"address": "100 SE Test Ave Unit 2, Portland, OR 97215", **COORDS}).json()
    assert unit["status"] == "needs_confirmation"


def test_a_wrong_zip_or_a_far_position_is_not_a_match(app):
    wrong = app.post("/resolve", json={"address": "100 SE Test Ave, Portland, OR 97202", **COORDS}).json()
    assert wrong["status"] == "needs_confirmation"
    far = app.post("/resolve", json={"address": ADDRESSES[0], "lat": COORDS["lat"] + 0.02, "lng": COORDS["lng"]}).json()
    assert all(c["property_id"] is None for c in far["candidates"])


def test_other_cities_answer_exactly_like_the_standard_app(app, settings, geocoder):
    with TestClient(create_app(settings=settings, geocoder=geocoder)) as standard:
        body = estimate_body(SEATTLE_HOUSE)
        assert app.post("/estimate", json=body).json() == standard.post("/estimate", json=body).json()
        cities = {c["id"]: c for c in app.get("/cities").json()["cities"]}
        before = {c["id"]: c for c in standard.get("/cities").json()["cities"]}
    assert cities.pop("portland")["sale_basis"] == "per_house_model"
    assert before.pop("portland")["sale_basis"] == "area_level_model"
    assert cities == before


def test_without_the_model_file_portland_stays_area_level(settings, geocoder):
    (settings.model_dir / "portland.joblib").unlink()
    with TestClient(create_portland_app(settings, geocoder)) as app:
        result = app.post("/estimate", json=estimate_body(COORDS, property_id=IDS[0])).json()
    assert cards(result)["buy_unfurnished"]["basis"] == "area_level_model"


def test_a_model_not_marked_as_real_is_refused(package):
    with pytest.raises(ValueError):
        PortlandEstimator(None, None, package, False, portland={"synthetic_training_data": True})
