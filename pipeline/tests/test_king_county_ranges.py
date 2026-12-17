"""The King County self-correcting range: per city, sized only on that city's earlier misses."""
import numpy as np
import pandas as pd

from pipeline import train_king_county_local as kc


class One:
    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.full(len(X), 100.0)


def _evaluation(cities):
    # Every city sells once a day; misses are 5% until 2025, then 50%.
    date = pd.date_range("2024-01-01", "2025-02-03", freq="D")
    rows = pd.DataFrame([(d, c) for d in date for c in cities], columns=["record_date", "city"])
    when = rows["record_date"].to_numpy()
    sign = np.where(np.arange(len(rows)) % 2, 1, -1)
    noise = np.where(when >= np.datetime64("2025-01-01"), 0.5, 0.05) * sign
    masks = {"val": when < np.datetime64("2024-07-01"),
             "cal": (when >= np.datetime64("2024-07-01")) & (when < np.datetime64("2024-10-01")),
             "test": when >= np.datetime64("2024-10-01")}
    rows["_extra"] = False
    return {"masks": masks, "X": np.zeros((len(rows), 3)), "y": 100.0 * (1 + noise), "make": One, "df": rows}, rows


def test_each_city_is_sized_only_on_its_own_earlier_misses():
    ev, rows = _evaluation(["Kent", "Renton"])
    out = kc.self_correcting_ranges(ev, step=0.0)
    assert set(out) == {"Kent", "Renton"}
    test_dates = rows.loc[ev["masks"]["test"], "record_date"]
    january = ((test_dates >= "2025-01-01") & (test_dates < "2025-02-01")).mean()
    for city in out.values():
        assert abs(city["coverage_on_test"] - (1 - january)) < 0.01   # January's jump is missed, February caught up
        assert abs(city["range_half_width"] - 0.5) < 1e-9
        assert city["level_now"] == 0.8


def test_a_city_with_too_few_calibration_sales_is_left_out():
    ev, rows = _evaluation(["Kent"])
    keep = ~((rows["record_date"] >= "2024-07-01") & (rows["record_date"] < "2024-10-01")).to_numpy() | (
        np.arange(len(rows)) % 3 == 0)                       # about 31 calibration sales, under the 50 needed
    ev = {**ev, "masks": {k: v[keep] for k, v in ev["masks"].items()}, "X": ev["X"][keep], "y": ev["y"][keep],
          "df": rows[keep].reset_index(drop=True)}
    assert kc.self_correcting_ranges(ev) == {}


def test_san_francisco_serves_its_own_models_latest_misses():
    from pipeline.train_san_francisco import self_correcting_interval
    ev, _ = _evaluation(["Anywhere"])
    out = self_correcting_interval({**ev, "model": One()}, {"relative_half_width": 0.3, "target_coverage": 0.8,
                                                             "measured_coverage_on_test": 0.85, "method": "x"})
    assert out["one_width_coverage_on_test"] == 0.85 and "self-correcting" in out["method"]
    assert out["relative_half_width"] == 0.5          # the latest sales missed by 50%, so the range caught up
