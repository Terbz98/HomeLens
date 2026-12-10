"""The previous-sale clue: only earlier sales, moved forward by the ZIP index, ignored for rebuilt houses."""
import math

import numpy as np
import pandas as pd

from pipeline import sale_history as sh

HISTORY = pd.DataFrame({
    "property_id": ["A", "A", "B", "C"],
    "sale_date": pd.to_datetime(["2015-06-10", "2020-03-02", "2024-01-15", "2010-05-01"]),
    "price": [500000.0, 700000.0, 900000.0, 300000.0],
})
INDEX = pd.Series({("98103", "2015-06"): 100.0, ("98103", "2020-03"): 150.0, ("98103", "2024-01"): 180.0,
                   ("98103", "2024-02"): 180.0, ("98103", "2025-01"): 200.0, ("98103", "2010-05"): 80.0})


def test_previous_sale_is_the_latest_earlier_one_moved_forward_by_the_index():
    sales = pd.DataFrame({"property_id": ["A", "B", "D"], "zip": ["98103"] * 3,
                          "record_date": ["2025-01-20", "2024-02-01", "2025-01-20"]})
    out = sh.add_previous_sale(sales, HISTORY, INDEX)
    # A: the 2020 sale (not the 2015 one), 700,000 * 200 / 150
    assert math.isclose(out.loc[0, "prev_sale_adj_log"], math.log(700000 * 200 / 150), rel_tol=1e-9)
    assert round(out.loc[0, "years_since_prev_sale"], 1) == 4.9
    # B sold 17 days before: the same deal recorded twice, so it does not count
    assert np.isnan(out.loc[1, "prev_sale_adj_log"])
    # D never sold before
    assert np.isnan(out.loc[2, "prev_sale_adj_log"])


def test_a_later_sale_is_never_used():
    sales = pd.DataFrame({"property_id": ["A"], "zip": ["98103"], "record_date": ["2016-01-05"]})
    out = sh.add_previous_sale(sales, HISTORY, INDEX)
    # Only the 2015 sale is before 2016; the 2020 sale must not leak in (no 2016 index value: left empty)
    assert np.isnan(out.loc[0, "prev_sale_adj_log"])


def test_a_house_rebuilt_after_its_previous_sale_ignores_that_sale():
    sales = pd.DataFrame({"property_id": ["C"], "zip": ["98103"], "record_date": ["2025-01-20"]})
    features = pd.DataFrame({"year_built": [2015.0], "year_renovated": [0.0]}, index=pd.Index(["C"], name="property_id"))
    assert np.isnan(sh.add_previous_sale(sales, HISTORY, INDEX, features).loc[0, "prev_sale_adj_log"])
    features.loc["C", "year_built"] = 1950.0
    assert math.isclose(sh.add_previous_sale(sales, HISTORY, INDEX, features).loc[0, "prev_sale_adj_log"],
                        math.log(300000 * 200 / 80), rel_tol=1e-9)
