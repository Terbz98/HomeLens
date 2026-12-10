"""San Francisco's tax-roll clue: prices come from the roll after the sale, the clue from the roll before."""
import math

import numpy as np
import pandas as pd

from pipeline import san_francisco_values as sfv

VALUES = pd.DataFrame({
    "property_id": ["sf-1", "sf-1", "sf-1", "sf-2"],
    "closed_roll_year": [2019, 2020, 2021, 2021],
    "assessed_total": [500000.0, 1000000.0, 1020000.0, 800000.0],
    "reset_date": pd.to_datetime(["2015-03-01", "2019-06-01", "2019-06-01", "2021-02-01"]),
    "assessor_neighborhood_code": ["1A", "1A", "1A", "2B"],
})
INDEX = pd.Series({("94110", "2019-06"): 100.0, ("94110", "2022-05"): 130.0})


def test_a_sale_is_priced_from_the_roll_of_the_following_year_only():
    resets = sfv.reset_sales(VALUES)
    # sf-1 sold 2019-06: the 2020 roll holds the reset value. sf-2's 2021 reset has no 2022 roll here.
    assert resets.to_dict("records") == [{"property_id": "sf-1", "record_date": pd.Timestamp("2019-06-01"),
                                          "price_usd": 1000000.0}]


def test_the_clue_uses_the_roll_before_the_sale_moved_back_and_forward():
    rows = pd.DataFrame({"property_id": ["sf-1", "sf-2"], "zip": ["94110", "94110"],
                         "record_date": ["2022-05-10", "2021-03-01"]})
    out = sfv.add_clue(rows, VALUES, INDEX)
    # Roll 2021: 1,020,000, reset in 2019, so two years of growth at most 2% are taken back off,
    # then the ZIP index moves it from 2019-06 to 2022-05.
    expected = math.log(1020000 / 1.02 ** 2) + math.log(130 / 100)
    assert math.isclose(out.loc[0, "prev_sale_adj_log"], expected, rel_tol=1e-9)
    assert round(out.loc[0, "years_since_prev_sale"], 1) == 2.9
    # sf-2 sold in 2021: its 2020 roll is missing, so there is no clue (never the 2021 roll of its own sale)
    assert np.isnan(out.loc[1, "prev_sale_adj_log"])
