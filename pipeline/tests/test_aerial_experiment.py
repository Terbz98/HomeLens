import math

from pipeline.aerial_experiment import mercator_xy


def test_mercator_origin_and_edge():
    assert all(abs(v) < 1e-6 for v in mercator_xy(0.0, 0.0))
    x, _ = mercator_xy(0.0, 180.0)
    assert math.isclose(x, 20037508.34, rel_tol=1e-9)


def test_mercator_stretches_by_one_over_cos_latitude():
    # 0.001 degrees of latitude near Seattle is about 111 m on the ground and 111 / cos(47.6) in Mercator.
    _, y0 = mercator_xy(47.6, -122.3)
    _, y1 = mercator_xy(47.601, -122.3)
    assert math.isclose(y1 - y0, 111.2 / math.cos(math.radians(47.6)), rel_tol=0.01)
