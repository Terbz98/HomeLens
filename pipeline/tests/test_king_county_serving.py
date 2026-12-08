"""The packaged King County model must give the app exactly the inputs and prices the evaluation measured.
SYNTHETIC data only."""
import numpy as np
import pandas as pd
import pytest

from core import zip_relative as zrel
from pipeline import king_county_serving as kcs
from pipeline import train_zip_relative as zr
from pipeline.tests.test_zip_relative import _houses, _zips


def test_packaged_features_and_prices_match_the_evaluation_pipeline():
    rng = np.random.default_rng(3)
    zips = _zips("980", 6, 47.60, -122.20, 500_000, 1_500_000, rng)
    sales, features, parcels, history = _houses(zips, 600, "Bellevue", "B", rng)
    parcels = parcels.assign(city="Bellevue", city_id="bellevue",
                             address=["%d Test St, Bellevue, WA %s" % (i, z) for i, z in enumerate(parcels["zip"])])

    # The evaluation pipeline's own inputs and a small model fitted on them.
    rows, _ = zr.prepare(sales, features, parcels, history)
    cols = zr.SERVED_VARIANTS["house_vs_zip_and_neighbors_and_zip_level"]
    regressor = zr.regressor_candidates()["gbm_lr0.05_leaf20"]()
    model = zr.ZipRelativeModel(regressor, cols).fit(rows, rows["price_usd"].to_numpy())

    latest = history.sort_values("month").drop_duplicates("zip", keep="last")
    zip_table = pd.DataFrame({"zip": latest["zip"], "zhvi_usd": latest["zhvi_usd"], "zhvi_month": latest["month"]})
    chosen = "zip_relative_house_vs_zip_and_neighbors_and_zip_level"
    report = {
        "selection": {"input_set_chosen_on_tuning_cities": "house_vs_zip_and_neighbors_and_zip_level"},
        "cities": {"Bellevue": {"role": "tuning", "interval_coverage_on_test_rows": {"tuning_cities": 0.7},
                                "test_rows": {chosen: {"n": 50, "mae": 1.0}, "zillow_zip_value": {"mae": 2.0}}}},
        "all_final_test_cities_interval_coverage": {"tuning_cities": 0.8}, "tuning_cities": ["Bellevue"],
    }
    artifact = kcs.build(parcels, features, zip_table,
                         {"model": model, "model_version": "v", "input_set": "x", "neighbors_k": zr.NEIGHBORS_K,
                          "interval": {"relative_half_width": 0.2, "target_coverage": 0.8, "method": "m"}}, report)

    assert [c["id"] for c in artifact["cities"]] == ["bellevue"]
    assert artifact["cities"][0]["measured_coverage_on_test"] == 0.7
    stored = artifact["houses"].loc[rows["property_id"]]
    plain = [c for c in cols if c != zr.ZIP_LEVEL]
    assert np.allclose(stored[plain].to_numpy(float), rows[plain].to_numpy(float), equal_nan=True)

    # With the same ZIP value, the app's price equals the evaluated model's price.
    sample = rows.head(30)
    for r, expected in zip(sample.itertuples(), model.predict(sample)):
        packaged = dict(artifact, zip_values={r.zip: {"zhvi_usd": r.zhvi_usd, "month": "m"}})
        assert zrel.predict(packaged, r.property_id)["price"] == pytest.approx(expected, rel=1e-9)
    assert "lat" not in artifact["feature_cols"] and "lon" not in artifact["feature_cols"]
