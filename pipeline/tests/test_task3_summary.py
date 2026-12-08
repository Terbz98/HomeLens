"""The Task 3 summary is built only from the saved reports. Checked on SMALL HAND-MADE reports."""
import json

import pytest

from pipeline import task3_summary as ts


def _m(mae, n=100):
    return {"n": n, "mae": mae, "median_percent_error": 10.0}


def _reports():
    chosen = "house_vs_zip_and_neighbors_and_zip_level"
    pooled = {"zillow_zip_value": _m(400_000), "zip_relative_house_record": _m(500_000),
              "zip_relative_" + chosen: _m(200_000), "seattle_house_model_absolute": _m(230_000),
              "local_house_model_reference": _m(150_000)}
    kc = {
        "target": "log(sale price) - log(Zillow ZIP value in the sale month)", "neighbors_k": 50,
        "trained_on": "Seattle sales only", "seattle_rows": {"kept_with_a_typical_house_for_the_zip": 9000},
        "selection": {"input_set_chosen_on_tuning_cities": chosen},
        "all_tuning_cities": {"zillow_zip_value": _m(345_000), "zip_relative_house_record": _m(585_000),
                              "zip_relative_" + chosen: _m(231_000)},
        "all_final_test_cities": pooled, "all_final_test_cities_interval_coverage": {"tuning_cities": 0.815},
        "seattle_test": {"zillow_zip_value": _m(486_000), "seattle_house_model_absolute": _m(158_000),
                         "zip_relative_" + chosen: _m(178_000)},
        "cities": {"Auburn": {"zip_relative_vs_zillow": {"verdict": "no measurable difference"}},
                   "Kirkland": {"zip_relative_vs_zillow": {"verdict": "the second model is better"}}},
        "tuning_cities": ["Kent"], "final_test_cities": ["Auburn", "Kirkland"],
    }
    pz = {
        "portable_columns": ["living_sqft", "lot_sqft"], "chosen": "portable_x",
        "all_final_test_cities": {"zillow_zip_value": _m(400_000), "portable_x": _m(246_000),
                                  "local_house_model_reference": _m(150_000)},
        "san_francisco": {"test_rows": {"zillow_zip_value": _m(1_650_000), "portable_x": _m(1_300_000),
                                        "local_house_model_reference": _m(880_000)}, "interval_coverage": 0.356},
        "san_francisco_by_sale_year": {
            "2018": {"median_log_ratio_actual": 0.24, "median_log_ratio_predicted": 0.10},
            "2026": {"median_log_ratio_actual": 0.38, "median_log_ratio_predicted": 0.14}},
    }
    stat = lambda v: {"mean": v, "p10": v, "p90": v}
    pt = {"fixed": {"zillow": _m(142_000), "portable": dict(_m(105_000), range_coverage=0.816),
                    "local": _m(78_000)},
          "calibrated": {"50": {"portable_k": {"mae": stat(104_800), "range_coverage": stat(0.742),
                                               "offset": stat(-0.027)}}},
          "success": True}
    return kc, pz, pt


def test_summary_quotes_the_report_numbers_and_no_em_dash():
    text = ts.render(*_reports())
    for figure in ("$585,000", "$345,000", "$231,000", "$200,000", "$246,000", "$105,000", "$104,800",
                   "$1,300,000", "35.6%", "81.6%", "74.2%", "81.5%"):
        assert figure in text, figure
    assert "within chance in Auburn" in text
    assert "All three criteria were met" in text
    assert "Do not edit by hand" in text and chr(8212) not in text


def test_missing_reports_are_named(tmp_path):
    (tmp_path / "zip_relative_evaluation.json").write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="portland_transfer_test.json"):
        ts.load_reports(tmp_path)
