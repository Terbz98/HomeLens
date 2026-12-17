"""Portland record building, sale rules and training, on small made-up tables."""
import numpy as np
import pandas as pd
import pytest

from core import portland as pdx
from pipeline import portland, train_portland


@pytest.mark.parametrize("text, key", [
    ("3024 N KILPATRICK ST", "3024 N KILPATRICK ST"),
    ("3024 North Kilpatrick Street, Portland, OR 97217", "3024 N KILPATRICK ST"),
    ("1620 SE 157th Ave., Portland, OR", "1620 SE 157TH AVE"),
    ("4522 Northeast 112th Avenue, Portland", "4522 NE 112TH AVE"),
    ("1023-1039 SE 21ST AVE", ""),            # a range is not one house
    ("618 NW 12TH AVE UNIT #409", ""),        # a unit is not a detached house
    ("12 Main St, Portland, OR", ""),         # no quadrant, so it could be several streets
    ("", ""), (None, ""),
])
def test_street_key(text, key):
    assert pdx.street_key(text) == key


def test_display_address_round_trips_to_the_same_key():
    shown = pdx.display_address("1620 SE 157TH AVE", "97233")
    assert shown == "1620 SE 157th Ave, Portland, OR 97233"
    assert pdx.street_key(shown) == "1620 SE 157TH AVE"


def test_county_and_footprint_lot_numbers_agree():
    assert portland.taxlot_key("1N2E29BB  -05600") == portland.taxlot_key("1N2E29BB  5600") == "1N2E29BB-5600"
    assert portland.taxlot_key("1N1E20    -00800") == portland.taxlot_key("1N1E20    800")
    assert portland.taxlot_key("nonsense") == ""


def house(**changes):
    row = {"property_id": "pdx-R1", "PROPID": "R1", "price_usd": 500000.0, "sale_date": pd.Timestamp("2024-05-10"),
           "deed_date": pd.Timestamp("2024-05-14"), "DEED_TYPE": "WD", "INST_NUM": "2024001", "year_built": 1940,
           "SALEDATE": "202405", "SALEPRICE": 500000}
    return {**row, **changes}


@pytest.mark.parametrize("changes", [
    {"price_usd": 1.0}, {"DEED_TYPE": "QCD"}, {"sale_date": pd.Timestamp("2018-05-10")},
    {"deed_date": pd.Timestamp("2025-05-14")}, {"deed_date": pd.NaT}, {"year_built": 2024}, {"SALEPRICE": 450000},
    {"INST_NUM": "2024777"},                  # this deed also covers another parcel
    {"INST_NUM": np.nan},
])
def test_sales_that_do_not_price_one_house_are_dropped(changes):
    documents = pd.DataFrame({"PROPID": ["R1", "R1", "R9"], "INST_NUM": ["2024001", "2024777", "2024777"]})
    kept, _ = portland.market_sales(pd.DataFrame([house(), house(**changes)]), documents)
    assert len(kept) == 1 and kept.index[0] == 0


def test_a_different_metro_sale_month_is_a_different_sale_not_a_contradiction():
    documents = pd.DataFrame({"PROPID": ["R1"], "INST_NUM": ["2024001"]})
    kept, counts = portland.market_sales(pd.DataFrame([house(SALEDATE="202609", SALEPRICE=700000)]), documents)
    assert len(kept) == 1 and counts["of_which_metro_confirms_month_and_price"] == 0


def test_no_personal_fields_are_requested():
    requested = {f for layer in portland.LAYERS for f in layer["fields"].split(",")}
    assert not requested & {"NAME", "NAME2", "ADDR1", "ADDR2", "OWNER", "OWNERTYPE"}


def write_raw(raw, building="House", units=1):
    pd.DataFrame([{"PROPID": "R1", "MAPTAXLOT": "1N1E09CB  -15100", "SITUSADDR": "3024 N KILPATRICK ST",
                   "SITUSUNITNUM": None, "SITUSZIP": "97217", "PROPCLASS": "101", "IMP_COUNT": 1, "UNITS": units,
                   "DEED_TYPE": "WD", "INST_NUM": "2024001", "SALE_PRICE": 500000, "SALE_DATE": 1715299200000,
                   "DEED_DATE": 30025123200000, "ACTYEARBUILT": 1940, "MAIN_SQFT": 1170, "SIZESQFT": 5300}]
                 ).to_csv(raw / "county_houses.csv", index=False)
    pd.DataFrame([{"PRIMACCNUM": "R1", "SALEDATE": "202405", "SALEPRICE": 500000, "lon": -122.697, "lat": 45.5818}]
                 ).to_csv(raw / "rlis_taxlots.csv", index=False)
    pd.DataFrame([["1N1E09CB  15100", "Garage", 1, 10, 300], ["1N1E09CB  15100", building, 2, 0, 900]],
                 columns=["STATE_ID", "BLDG_TYPE", "NUM_STORY", "AVG_HEIGHT", "AREA"]
                 ).to_csv(raw / "rlis_footprints.csv", index=False)
    pd.DataFrame([{"street": "3024 N Kilpatrick St", "unit": None, "parcel_apn": "R1",
                   "property_type": "single_family", "beds": "3", "baths": "1.5"}]
                 ).to_csv(raw / portland.ROOMS_FILE, index=False)


def test_house_record_joins_the_four_sources(tmp_path):
    write_raw(tmp_path)
    houses, counts = portland.house_records(tmp_path)
    row = houses.iloc[0]
    assert row["property_id"] == "pdx-R1" and row["address"] == "3024 N Kilpatrick St, Portland, OR 97217"
    assert (row["living_sqft"], row["lot_sqft"], row["year_built"]) == (1170, 5300, 1940)
    assert (row["bedrooms"], row["bathrooms"], row["stories"], row["footprint_sqft"]) == (3, 1.5, 2, 900)
    assert np.isnan(row["height_ft"])         # the city writes 0 for unknown
    assert row["sale_date"] == pd.Timestamp("2024-05-10") and pd.isna(row["deed_date"])  # impossible year 2921
    assert counts["houses_with_living_area_lot_and_year_built"] == 1


@pytest.mark.parametrize("changes", [{"building": "Rowhouse"}, {"building": "Duplex"}, {"units": 2}])
def test_attached_and_multi_unit_buildings_are_left_out(tmp_path, changes):
    write_raw(tmp_path, **changes)
    houses, _ = portland.house_records(tmp_path)
    assert houses.empty


def test_lookup_needs_the_required_facts_only():
    table = pd.DataFrame([[1500, 5000, 1920] + [np.nan] * 5, [1500, np.nan, 1920] + [1] * 5],
                         columns=pdx.FEATURE_COLUMNS, index=["a", "b"])
    assert pdx.describe(pdx.lookup(table, "a")) == "1,500 sq ft living area, built 1920, 5,000 sq ft lot"
    assert pdx.lookup(table, "b") is None and pdx.lookup(table, "c") is None and pdx.lookup(table, None) is None


class Area:
    def predict(self, X):
        return np.full(len(X), 500000.0)


def test_training_beats_the_area_average_and_never_tests_on_a_trained_house(tmp_path):
    rng = np.random.default_rng(0)
    n = 1100   # enough calibration sales (110) for a range
    table = pd.DataFrame({"property_id": ["pdx-R%d" % i for i in range(n)], "address": "1 N Test St", "zip": "97217",
                          "lat": rng.uniform(45.5, 45.6, n), "lon": rng.uniform(-122.7, -122.6, n),
                          "living_sqft": rng.uniform(800, 3500, n), "lot_sqft": 5000.0, "year_built": 1950.0,
                          "bedrooms": 3.0, "bathrooms": 2.0, "stories": 1.0, "height_ft": 15.0, "footprint_sqft": 1200.0})
    sales = table.assign(price_usd=250 * table["living_sqft"] * rng.normal(1, 0.05, n), synthetic=False,
                         record_date=pd.date_range("2022-01-01", periods=n).strftime("%Y-%m-%d"))
    months = pd.period_range("2022-01", "2025-01", freq="M").astype(str)
    history = pd.DataFrame({"zip": "97217", "month": months, "zhvi_usd": 500000.0})
    houses, parcels = table[["property_id", *pdx.FEATURE_COLUMNS]], table[list(portland.PARCEL_COLUMNS)]
    bundle, report = train_portland.train_portland(sales, history, Area(), houses, parcels)
    test = report["test_comparison"]
    assert test["house_model"]["mae"] < 0.5 * test["current_area_estimate"]["mae"]
    assert report["houses_in_both_training_and_test"] == 0
    assert report["splits"]["train"]["to"] < report["splits"]["test"]["from"]
    assert report["all_current_houses"]["n"] == n
    assert bundle["synthetic_training_data"] is False and "_eval" not in bundle["house"]
    interval = bundle["house"]["interval"]
    assert "re-sized monthly" in interval["method"] and len(interval["price_groups"]) == 4
    assert interval["price_groups"][-1]["up_to_usd"] is None and 0 < interval["measured_coverage_on_test"] <= 1
    train_portland.write_markdown(report, {"sales": n}, tmp_path / "doc.md")
    doc = (tmp_path / "doc.md").read_text(encoding="utf-8")
    assert "Portland house model" in doc and "re-sized each month" in doc
    with pytest.raises(ValueError):
        train_portland.train_portland(sales.assign(synthetic=True), history, Area(), houses, parcels)


def test_a_months_range_uses_only_earlier_misses():
    # Misses grow ten times in the last month; a range sized only on earlier months must miss most of it.
    n = 400
    date = pd.date_range("2024-01-01", periods=n, freq="D")
    X = np.column_stack([np.arange(n), np.zeros(n), np.zeros(n)]).astype(float)
    noise = np.where(date >= "2025-01-01", 0.5, 0.05) * np.where(np.arange(n) % 2, 1, -1)

    class One:
        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.full(len(X), 100.0)

    masks = {"val": date < "2024-07-01", "cal": (date >= "2024-07-01") & (date < "2024-10-01"),
             "test": date >= "2024-10-01"}
    evaluation = {"masks": masks, "X": X, "y": 100.0 * (1 + noise), "make": One,
                  "df": pd.DataFrame({"record_date": date})}
    out = train_portland.recent_ranges(evaluation, {"target_coverage": 0.8, "measured_coverage_on_test": 0.0},
                                       groups=1, step=0.0)
    assert out["level_now"] == 0.8                               # no step: the level never moves
    january = (date[masks["test"]] >= "2025-01-01") & (date[masks["test"]] < "2025-02-01")
    assert out["measured_coverage_on_test"] == pytest.approx(1 - january.mean(), abs=0.01)   # February has caught up
    assert out["relative_half_width"] == pytest.approx(0.5)     # the served range has caught up

    # With a step, months where every sale fell inside lower the level, and the bad January raises it again.
    moved = train_portland.recent_ranges(evaluation, {"target_coverage": 0.8, "measured_coverage_on_test": 0.0},
                                         groups=1, step=0.002)
    assert moved["level_now"] != 0.8 and moved["adaptive_step"] == 0.002
