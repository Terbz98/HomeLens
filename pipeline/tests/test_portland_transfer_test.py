"""Portland transfer test: calibration arithmetic, and the protocol on SYNTHETIC data whose level is off."""
import numpy as np
import pandas as pd
import pytest

from pipeline import portable_zip_relative as pz
from pipeline import portland_transfer_test as pt
from pipeline import train_zip_relative as zr
from pipeline.tests.test_zip_relative import _houses, _zips


def test_calibrate_uses_the_median_gap_and_a_conformal_range():
    actual = np.log([1.10, 1.20, 1.30, 1.40, 1.50])
    cal = pt.calibrate(actual, np.zeros(5))
    assert cal["offset"] == pytest.approx(np.log(1.30))
    # Corrected predictions are all 1.30; relative errors 0.154, 0.077, 0, 0.077, 0.154.
    # ceil(6 * 0.8) = 5th smallest error.
    assert cal["relative_half_width"] == pytest.approx(0.2 / 1.3)
    assert pt.apply([100.0], [0.0], cal) == pytest.approx([130.0])


def test_protocol_constants_match_the_docstring():
    assert pt.K_VALUES == (25, 50, 100, 200) and pt.PRIMARY_K == 50 and pt.DRAWS == 20
    assert pt.SUCCESS_COVERAGE == (0.70, 0.90)
    assert "committed before any Portland result was looked at" in " ".join(pt.__doc__.split())


def _prepared(zips, n, city, prefix, rng, size, level=1.0):
    sales, feats, parcels, history = _houses(zips, n, city, prefix, rng, size=size)
    sales["price_usd"] = (sales["price_usd"] * level).round()
    sales = sales.merge(feats[list(pz.PORTABLE_COLUMNS)], left_on="property_id", right_index=True)
    rows, _ = pz.prepare(sales, feats, parcels, history)
    return rows


def test_a_few_local_sales_fix_a_level_that_is_off(tmp_path):
    rng = np.random.default_rng(3)
    seattle = _prepared(_zips("981", 20, 47.62, -122.33, 600_000, 1_400_000, rng), 1500, "Seattle", "S", rng, 1.0)
    model = zr.ZipRelativeModel(zr.regressor_candidates()["gbm_lr0.05_leaf50"](),
                                pz.SERVED_VARIANTS["portable_vs_zip_typical_and_zip_level"])
    model.fit(seattle, seattle["price_usd"].to_numpy(dtype=float))
    # Portland's sales sit 30% above what Seattle taught the model, like San Francisco's detached houses.
    portland = _prepared(_zips("972", 12, 45.52, -122.65, 450_000, 800_000, rng), 1200, "Portland", "P", rng, 1.1,
                         level=1.3)
    report = pt.run(portland, model, {"relative_half_width": 0.10}, pz.PORTABLE_COLUMNS)

    fixed, c50, d50 = report["fixed"], report["calibrated"]["50"]["portable_k"], report["calibrated"]["50"]["zillow_k"]
    assert report["test_rows"] > 0 and report["older_rows"] > 200
    assert c50["offset"]["mean"] == pytest.approx(np.log(1.3), abs=0.08)
    assert c50["mae"]["mean"] < 0.8 * fixed["portable"]["mae"]
    assert c50["mae"]["mean"] < d50["mae"]["mean"]
    assert 0.6 <= c50["range_coverage"]["mean"] <= 0.95
    assert set(report["calibrated"]) == {"25", "50", "100", "200"}
    assert report["success_criteria"]["1_calibrated_beats_uncalibrated"]
    assert "local" in fixed

    doc = tmp_path / "report.md"
    pt.write_markdown(report, doc)
    text = doc.read_text(encoding="utf-8")
    assert "Success criteria stated before the run" in text and "## Every K" in text and chr(8212) not in text
