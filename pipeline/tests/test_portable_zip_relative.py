"""Portable ZIP-relative model: only shared house fields, Zillow history from the raw file, and an
end-to-end run on SYNTHETIC Seattle, King County and San Francisco data."""
import numpy as np
import pandas as pd
import pytest

from core import house_features
from pipeline import portable_zip_relative as pz
from pipeline.tests.test_zip_relative import MONTHS, _houses, _zips

KING_COUNTY_ONLY = {"grade", "condition", "view_score", "waterfront", "basement_sqft", "year_renovated",
                    "buildings_on_parcel"}


def test_portable_inputs_use_only_fields_both_counties_publish():
    for cols in pz.VARIANTS.values():
        bases = {c.split("_", 1)[1] if c.startswith(("prel_", "pnb_")) else c for c in cols}
        assert not bases & KING_COUNTY_ONLY
        assert not {"lat", "lon", "record_date", "zip"} & set(cols)


def test_zillow_history_reads_every_month_for_the_given_zips(tmp_path):
    (tmp_path / "zillow").mkdir()
    pd.DataFrame({"RegionID": [1, 2], "RegionName": ["94110", "9811"], "City": ["SF", "x"],
                  "2018-01-31": [1.0, 5.0], "2026-09-30": [2.0, None]}).to_csv(
        tmp_path / "zillow" / pz.ZILLOW_ZIP_FILE, index=False)
    out = pz.zillow_history(["94110", "09811"], tmp_path)
    assert sorted(zip(out["zip"], out["month"], out["zhvi_usd"])) == [
        ("09811", "2018-01", 5.0), ("94110", "2018-01", 1.0), ("94110", "2026-09", 2.0)]


def _city(zips, n, city, prefix, rng, size):
    sales, feats, parcels, history = _houses(zips, n, city, prefix, rng, size=size)
    return sales, feats, parcels, history


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    rng = np.random.default_rng(7)
    sea_z = _zips("981", 20, 47.62, -122.33, 600_000, 1_400_000, rng)
    kent_z = _zips("980", 10, 47.38, -122.23, 380_000, 700_000, rng)
    auburn_z = _zips("982", 10, 47.30, -122.21, 350_000, 650_000, rng)
    sf_z = _zips("941", 12, 37.76, -122.44, 1_100_000, 2_400_000, rng)
    sea = _city(sea_z, 1500, "Seattle", "S", rng, 1.0)
    kent = _city(kent_z, 700, "Kent", "K", rng, 1.4)
    auburn = _city(auburn_z, 700, "Auburn", "A", rng, 1.3)
    sf_sales, sf_feats, sf_parcels, sf_hist = _city(sf_z, 900, "San Francisco", "F", rng, 0.8)
    # San Francisco sales carry their own fields, as pipeline/san_francisco.py writes them.
    sf_sales = sf_sales.merge(sf_feats[list(pz.PORTABLE_COLUMNS)], left_on="property_id", right_index=True)
    # Its ZIP values come only from the raw Zillow file.
    raw = tmp_path_factory.mktemp("raw")
    (raw / "zillow").mkdir()
    wide = sf_hist.assign(month=sf_hist["month"] + "-28").pivot(index="zip", columns="month", values="zhvi_usd")
    wide.reset_index().rename(columns={"zip": "RegionName"}).to_csv(raw / "zillow" / pz.ZILLOW_ZIP_FILE, index=False)
    return {
        "seattle_sales": sea[0], "seattle_features": sea[1], "seattle_parcels": sea[2],
        "test_sales": pd.concat([kent[0], auburn[0]], ignore_index=True),
        "test_features": pd.concat([kent[1], auburn[1]]),
        "test_parcels": pd.concat([kent[2], auburn[2]], ignore_index=True),
        "kc_history": pd.concat([sea[3], kent[3], auburn[3]], ignore_index=True),
        "sf_sales": sf_sales, "sf_features": sf_feats[list(pz.PORTABLE_COLUMNS)], "sf_parcels": sf_parcels,
        "sf_local_cols": pz.PORTABLE_COLUMNS, "raw_dir": raw,
    }


def test_trained_on_seattle_works_in_san_francisco(data, tmp_path):
    artifact, report = pz.evaluate(data, tuning_cities=("Kent",))
    chosen = report["chosen"]
    assert chosen in pz.SERVED_VARIANTS and artifact["input_set"] == chosen
    sf = report["san_francisco"]["test_rows"]
    # Synthetic prices also depend on building grade, which the portable fields do not include,
    # so only part of the gap to the true price can be closed.
    assert sf[chosen]["mae"] < 0.9 * sf["zillow_zip_value"]["mae"]
    assert sf[chosen]["mae"] < sf["portable_record"]["mae"]
    assert "local_house_model_reference" in sf
    assert 0.6 <= report["san_francisco"]["interval_coverage"] <= 1.0
    auburn = report["cities"]["Auburn"]["test_rows"]
    assert pz.FULL_RECORD_KEY in auburn and auburn[pz.FULL_RECORD_KEY]["n"] == auburn[chosen]["n"]
    assert set(report["san_francisco_by_sale_year"]) <= {m[:4] for m in MONTHS}

    doc = tmp_path / "report.md"
    pz.write_markdown(report, doc)
    text = doc.read_text(encoding="utf-8")
    assert text.index("## San Francisco") < text.index("## King County final test cities")
    assert "(chosen)" in text and chr(8212) not in text
