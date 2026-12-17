"""Train and test the Portland per-house price model.

Usage (after the standard pipeline and pipeline.portland):
    python -m pipeline.train_portland

Uses the same recipe as Seattle's house model (pipeline/train.py, train_sale_model): sales are split by
date into train, validation, calibration and test, the settings are chosen on validation, and the test
sales are scored once. The input set is chosen the same way, on validation only.

Outputs: models/real/portland.joblib, reports/portland_evaluation.json, docs/portland_evaluation.md.
The shared model bundle is read (for the area-average comparison) and never changed.
"""
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd

from core import portland as pdx
from core.paths import PROCESSED_DIR, RAW_DIR, REAL_MODEL_DIR, REPORTS_DIR, ROOT
from pipeline.build_dataset import read_zillow_zip_file
from pipeline.portland import ROOMS_SOURCE, SOURCE
from pipeline.train import compare_errors, conformal_quantile, error_metrics, train_sale_model

DOC_PATH = ROOT / "docs" / "portland_evaluation.md"
ZILLOW_ZIP_FILE = "Zip_zhvi_uc_sfr_tier_0.33_0.67_sm_sa_month.csv"
INPUT_SETS: Dict[str, Tuple[str, ...]] = {
    "county_record": pdx.REQUIRED_COLUMNS,
    "county_record_and_footprint": pdx.REQUIRED_COLUMNS + pdx.FOOTPRINT_COLUMNS,
    "county_record_and_rooms": pdx.REQUIRED_COLUMNS + pdx.ROOM_COLUMNS,
    "county_record_rooms_and_footprint": pdx.FEATURE_COLUMNS,
}
LABELS = {
    "current_area_estimate": "Area average the app used before (Zillow ZIP values near the spot)",
    "zillow_zip_value_same_month": "Zillow ZIP value in the month of the sale",
    "location_only": "Location and date only, no house record",
    "house_model": "**Portland house model**",
}


def zillow_history(zips: pd.Series, raw: Path) -> pd.DataFrame:
    values, months = read_zillow_zip_file(raw / "zillow" / ZILLOW_ZIP_FILE)
    history = values.loc[values["zip"].isin(set(zips)), ["zip", *months]].melt(
        id_vars=["zip"], var_name="month", value_name="zhvi_usd")
    history["month"] = history["month"].str[:7]
    return history.dropna(subset=["zhvi_usd"])


def scores(actual: np.ndarray, prediction: np.ndarray) -> Dict:
    have = np.isfinite(prediction)
    y, p = actual[have], prediction[have]
    return {**error_metrics(y, p), "median_percent_error": round(100 * float(np.median(np.abs(p - y) / y)), 2)}


def group_widths(misses: np.ndarray, predicted: np.ndarray, target: float, groups: int):
    """Cut points between predicted-price groups, and each group's 80% range width."""
    edges = np.quantile(predicted, np.arange(1, groups) / groups)
    group = np.searchsorted(edges, predicted)
    return edges, np.array([conformal_quantile(misses[group == i], target) for i in range(groups)])


ADAPTIVE_STEP = 0.002   # chosen on the calibration months only (see docs/portland_evaluation.md)


def recent_ranges(evaluation: Dict, interval: Dict, groups: int = 4, step: float = ADAPTIVE_STEP) -> Dict:
    """Self-correcting range: re-sized each month on the latest misses, one width per predicted-price group.

    Replays the months from the first validation month on: each month the model is retrained on every earlier
    sale and predicts that month, so every miss is on sales the model had not seen. A month's range uses only
    the latest misses from before that month (as many as the calibration set). After each month the coverage
    level moves by `step` per sale: up when that month's sales fell outside more than 20% of the time, down
    when less (adaptive conformal inference, Gibbs and Candes 2021). The served range uses the latest misses
    and the latest level. Groups use the predicted price because the real price is unknown when the app runs.
    """
    masks, X, y, make = evaluation["masks"], evaluation["X"], evaluation["y"], evaluation["make"]
    date = pd.to_datetime(evaluation["df"]["record_date"]).to_numpy()
    month = pd.PeriodIndex(date, freq="M")
    replayed = month >= month[masks["val"]].min()
    predicted = np.full(len(y), np.nan)
    for mon in sorted(set(month[replayed])):
        now, before = month == mon, date < np.datetime64(mon.start_time)
        predicted[now] = make().fit(X[before], y[before]).predict(X[now])
    misses = np.abs(y - predicted) / predicted
    n, target, test = int(masks["cal"].sum()), interval["target_coverage"], masks["test"]
    order = np.where(replayed)[0]
    order = order[np.argsort(date[order], kind="stable")]
    level = target
    inside, group = np.zeros(len(y), dtype=bool), np.zeros(len(y), dtype=int)
    for mon in sorted(set(month[replayed])):
        recent = order[date[order] < np.datetime64(mon.start_time)][-n:]
        if len(recent) < n:
            continue
        now = month == mon
        edges, widths = group_widths(misses[recent], predicted[recent], min(max(level, 0.5), 0.999), groups)
        group[now] = np.searchsorted(edges, predicted[now])
        inside[now] = misses[now] <= widths[group[now]]
        level += step * float(np.sum(target - inside[now]))
    latest = order[-n:]
    level_now = min(max(level, 0.5), 0.999)
    edges, widths = group_widths(misses[latest], predicted[latest], level_now, groups)
    return dict(interval, method="split conformal on relative error, re-sized monthly, self-correcting level",
                relative_half_width=round(conformal_quantile(misses[latest], level_now), 4),
                measured_coverage_on_test=round(float(inside[test].mean()), 4),
                one_width_coverage_on_test=interval["measured_coverage_on_test"], n_latest_misses=n,
                adaptive_step=step, level_now=round(level_now, 4),
                price_groups=[{"up_to_usd": round(float(edges[i])) if i < groups - 1 else None,
                               "relative_half_width": round(float(widths[i]), 4),
                               "measured_coverage_on_test": round(float(inside[test & (group == i)].mean()), 4)}
                              for i in range(groups)])


def price_bands(y: np.ndarray, house: np.ndarray, area: np.ndarray) -> Dict:
    """Test error in four equal groups of houses, cheapest to dearest."""
    edges = np.quantile(y, [0.25, 0.5, 0.75])
    band = np.searchsorted(edges, y)
    out = {}
    for i, name in enumerate(("cheapest quarter", "second quarter", "third quarter", "dearest quarter")):
        g = band == i
        out[name] = {"n": int(g.sum()), "highest_price": round(float(y[g].max())),
                     "area_median_percent_error": scores(y[g], area[g])["median_percent_error"],
                     "house_median_percent_error": scores(y[g], house[g])["median_percent_error"],
                     "house_median_signed_percent": round(100 * float(np.median(house[g] / y[g] - 1)), 2)}
    return out


def train_portland(sales: pd.DataFrame, history: pd.DataFrame, area_model, houses: pd.DataFrame,
                   parcels: pd.DataFrame) -> Tuple[Dict, Dict]:
    if sales.empty or not sales["synthetic"].eq(False).all():
        raise ValueError("Portland training needs real sales")
    # Step 1: choose the input set on the validation split.
    trained, validation = {}, {}
    for name, columns in INPUT_SETS.items():
        model, report = train_sale_model(sales, None, columns)
        if model is None:
            raise ValueError("Too few Portland sales to train and test a model")
        trained[name] = (model, report)
        validation[name] = report["validation"][report["chosen_on_validation"]]["mae"]
    chosen = min(validation, key=validation.get)
    artifact, report = trained[chosen]
    evaluation = artifact.pop("_eval")
    if "relative_half_width" in (artifact["interval"] or {}):
        artifact["interval"] = report["interval"] = recent_ranges(evaluation, artifact["interval"])

    # Step 2: compare on the untouched test sales.
    mask = evaluation["masks"]["test"]
    rows, y = evaluation["df"][mask], evaluation["y"][mask]
    lookup = history.set_index(["zip", "month"])["zhvi_usd"]
    keys = zip(rows["zip"], rows["record_date"].dt.strftime("%Y-%m"))
    predictions = {
        "current_area_estimate": area_model.predict(rows[["lat", "lon"]].to_numpy(dtype=float)),
        "zillow_zip_value_same_month": np.array([lookup.get(k, np.nan) for k in keys], dtype=float),
        "location_only": evaluation["test_predictions"]["location_only_same_rows"],
        "house_model": evaluation["test_predictions"]["house_model"],
    }
    report["input_set_chosen_on_validation"] = chosen
    report["validation_mae_per_input_set"] = validation
    report["test_comparison"] = {name: scores(y, p) for name, p in predictions.items()}
    for name in ("current_area_estimate", "location_only"):
        versus = compare_errors(y, predictions[name], predictions["house_model"], rows["zip"].to_numpy())
        versus["verdict"] = versus["verdict"].replace("the photo model", "the house model")
        report["house_model_versus_" + name] = versus
    report["test_by_price"] = price_bands(y, predictions["house_model"], predictions["current_area_estimate"])
    # The calibrated half-width was sized on sales just before the test period.
    report["interval_note"] = "coverage measured month by month on the test sales, each month sized only on earlier sales"

    # Step 3: how different are the answers across the city's houses today?
    table = parcels.merge(houses, on="property_id", validate="one_to_one")
    X = np.column_stack([table["lat"], table["lon"], np.full(len(table), artifact["time_index"]),
                         *[table[c] for c in artifact["feature_cols"]]]).astype(float)
    per_house = artifact["model"].predict(X)
    area_now = area_model.predict(table[["lat", "lon"]].to_numpy(dtype=float))
    report["all_current_houses"] = {
        "n": int(len(table)),
        "share_at_least_10_percent_from_area_average": round(float(np.mean(np.abs(per_house / area_now - 1) >= 0.10)), 4),
        "price_5_50_95": [round(float(v)) for v in np.percentile(per_house, [5, 50, 95])],
        "area_average_5_50_95": [round(float(v)) for v in np.percentile(area_now, [5, 50, 95])]}

    stamp = datetime.now(timezone.utc)
    report["trained_at_utc"] = stamp.strftime("%Y-%m-%dT%H:%M:%SZ")
    report["model_version"] = "homelens-portland-%s" % stamp.strftime("%Y%m%d")
    report["sale_period"] = [str(sales["record_date"].min())[:10], str(sales["record_date"].max())[:10]]
    bundle = {"house": artifact, "features": houses.set_index("property_id"), "parcels": parcels,
              "model_version": report["model_version"], "price_source": SOURCE, "rooms_source": ROOMS_SOURCE,
              "sales_from": report["sale_period"][0], "sales_to": report["sale_period"][1],
              "synthetic_training_data": False}
    return bundle, report


def _usd(value: float) -> str:
    return ("-$%s" if value < 0 else "$%s") % format(int(round(abs(value))), ",")


def write_markdown(report: Dict, counts: Dict, path: Path = DOC_PATH) -> None:
    splits, interval, now = report["splits"], report["interval"], report["all_current_houses"]
    lines = ["# Portland house model: evaluation report", "",
             "Generated by `python -m pipeline.train_portland`. Do not edit by hand.", "",
             "- Model version: `%s`, trained (UTC) %s" % (report["model_version"], report["trained_at_utc"]),
             "- Sales: %s, from %s to %s" % (format(report["n_rows"], ","), *report["sale_period"]),
             "- Inputs: %s" % ", ".join(report["inputs"]),
             "- Input set and tree settings chosen on validation only: `%s`, `%s`"
             % (report["input_set_chosen_on_validation"], report["chosen_on_validation"]),
             "- Houses in both training and test: %d" % report["houses_in_both_training_and_test"], "",
             "| Split | Sales | From | To |", "|---|---:|---|---|"]
    lines += ["| %s | %d | %s | %s |" % (n, s["n"], s["from"], s["to"]) for n, s in splits.items()]
    lines += ["", "## Newest 20% of sales (test)", "",
              "Median test sale price %s." % _usd(report["test_median_sale_price"]), "",
              "| Model | Sales | MAE | RMSE | Median % error |", "|---|---:|---:|---:|---:|"]
    for name, s in report["test_comparison"].items():
        lines.append("| %s | %d | %s | %s | %.1f%% |" % (LABELS[name], s["n"], _usd(s["mae"]), _usd(s["rmse"]),
                                                         s["median_percent_error"]))
    lines.append("")
    for name, text in (("current_area_estimate", "the area average"), ("location_only", "location and date only")):
        c = report["house_model_versus_" + name]
        lines.append("House model versus %s: MAE lowered by %s, 95%% range %s to %s (whole ZIPs resampled): %s."
                     % (text, _usd(c["mae_lowered_by_usd"]), _usd(c["range_95_usd"][0]), _usd(c["range_95_usd"][1]),
                        c["verdict"]))
        lines.append("")
    if "price_groups" in interval:
        lines += ["Prediction range: one width per predicted-price group, re-sized each month on the latest %s "
                  "misses, with a self-correcting level: after each month the level rises if more than 20%% of that "
                  "month's sales fell outside, and falls if fewer (step %g per sale, chosen on the calibration months "
                  "only; level now %.1f%%). In a replay the model was retrained each month on every earlier sale, and "
                  "each month's range used only earlier sales. Target coverage %.0f%%, measured on test %.1f%%. One "
                  "width sized once on the calibration sales held %.1f%%." % (
                      format(interval["n_latest_misses"], ","), interval["adaptive_step"], 100 * interval["level_now"],
                      100 * interval["target_coverage"], 100 * interval["measured_coverage_on_test"],
                      100 * interval["one_width_coverage_on_test"]), "",
                  "Served range, from the latest misses:", "",
                  "| Predicted price | Range | Test sales inside (replay) |", "|---|---:|---:|"]
        low = 0
        for g in interval["price_groups"]:
            span = ("%s to %s" % (_usd(low), _usd(g["up_to_usd"])) if g["up_to_usd"] is not None
                    else "above %s" % _usd(low))
            lines.append("| %s | plus or minus %.1f%% | %.1f%% |" % (span, 100 * g["relative_half_width"],
                                                                    100 * g["measured_coverage_on_test"]))
            low = g["up_to_usd"]
        lines.append("")
    elif "relative_half_width" in interval:
        lines += ["Prediction range: plus or minus %.1f%%. Target coverage %.0f%%, measured on test %.1f%% (%s)."
                  % (100 * interval["relative_half_width"], 100 * interval["target_coverage"],
                     100 * interval["measured_coverage_on_test"], report["interval_note"]), ""]
    lines += ["## Test error by price", "",
              "| Houses | Sales | Up to | Area average, median % error | House model, median % error | "
              "House model, median over or under |", "|---|---:|---:|---:|---:|---:|"]
    for name, b in report["test_by_price"].items():
        lines.append("| %s | %d | %s | %.1f%% | %.1f%% | %+.1f%% |" % (
            name, b["n"], _usd(b["highest_price"]), b["area_median_percent_error"],
            b["house_median_percent_error"], b["house_median_signed_percent"]))
    lines += ["", "## Every current Portland house with a record", "",
              "- Houses that can get their own price: %s" % format(now["n"], ","),
              "- Share whose price is at least 10%% away from the area average: %.1f%%"
              % (100 * now["share_at_least_10_percent_from_area_average"]),
              "- Predicted price, 5th, 50th, 95th percentile: %s" % ", ".join(map(_usd, now["price_5_50_95"])),
              "- Area average, 5th, 50th, 95th percentile: %s" % ", ".join(map(_usd, now["area_average_5_50_95"])), "",
              "The served model is the chosen recipe refit on all sales, as for Seattle. The test numbers describe the "
              "version trained without the test sales.", "",
              "## Input sets compared (validation sales)", "", "| Input set | Validation MAE |", "|---|---:|"]
    lines += ["| %s | %s |" % (n, _usd(v)) for n, v in report["validation_mae_per_input_set"].items()]
    lines += ["", "## Rows left after each rule", "", "| Rule | Rows |", "|---|---:|"]
    lines += ["| %s | %s |" % (n.replace("_", " "), format(v, ",")) for n, v in counts.items() if isinstance(v, int)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    types = {"property_id": str, "zip": str}
    sales = pd.read_csv(PROCESSED_DIR / "portland_sales.csv", dtype=types)
    houses = pd.read_csv(PROCESSED_DIR / "portland_house_features.csv", dtype=types)
    parcels = pd.read_csv(PROCESSED_DIR / "portland_parcels.csv", dtype=types)
    area = joblib.load(REAL_MODEL_DIR / "bundle.joblib")["area_sale"]
    bundle, report = train_portland(sales, zillow_history(sales["zip"], RAW_DIR), area, houses, parcels)
    path = REAL_MODEL_DIR / "portland.joblib"
    tmp = path.with_suffix(".part")
    joblib.dump(bundle, tmp)
    tmp.replace(path)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "portland_evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    counts_path = REPORTS_DIR / "portland_data.json"
    counts = json.loads(counts_path.read_text(encoding="utf-8")) if counts_path.is_file() else {}
    write_markdown(report, counts)
    print(json.dumps(report["test_comparison"], indent=2))
    print("Report written to %s" % DOC_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
