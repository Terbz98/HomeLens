"""One house-price model for King County, trained on the county's own sales, served in seven more cities.

Usage (after pipeline.build_dataset and pipeline.king_county_cities):
    python -m pipeline.train_king_county_local

The Seattle model learns from Seattle sales only, and the ZIP-relative model (pipeline/train_zip_relative.py)
carries it to other cities. This model instead learns from the sales of Seattle and of the seven other cities
together (Auburn, Bellevue, Kent, Kirkland, Redmond, Renton, Shoreline), with the same inputs as the Seattle
model: location, sale month, the county house record and the house's previous sale (pipeline/sale_history.py).

Same rules as every other model here: sales split by date (oldest to newest: train, validation,
calibration, test), no house on both sides, settings chosen on validation, the range sized on calibration,
and each city scored once on its newest sales. On the same test sales it is compared with the Zillow ZIP
value of the sale month and with a model trained on the Seattle part only.

Outputs:
    models/real/king_county_local.joblib       read by the backend; preferred over king_county_cities.joblib
    reports/king_county_local_evaluation.json
    docs/king_county_local_evaluation.md       generated, do not edit by hand
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd

from core import house_features
from core import zip_relative as zrel
from core.paths import PROCESSED_DIR, RAW_DIR, REAL_MODEL_DIR, REPORTS_DIR, ROOT
from pipeline import sale_history as sh
from pipeline import train
from pipeline.king_county_serving import zip_cities

ARTIFACT_FILE = "king_county_local.joblib"
# Each city's price range is sized on that city's own calibration sales; a city with fewer uses the shared range.
MIN_CITY_CALIBRATION = 50
CITIES = ["Auburn", "Bellevue", "Kent", "Kirkland", "Redmond", "Renton", "Shoreline"]
ADAPTIVE_STEP = 0.002   # the step chosen for Portland (pipeline/train_portland.py), not tuned again here


def load(processed: Path):
    seattle = pd.read_csv(processed / "seattle_sales.csv", dtype={"zip": str, "property_id": str}).assign(city="Seattle")
    others = pd.read_csv(processed / "test_city_sales.csv", dtype={"zip": str, "property_id": str})
    sales = pd.concat([seattle, others[seattle.columns]], ignore_index=True)
    features = pd.concat([house_features.load_table(processed / "test_city_house_features.csv"),
                          house_features.load_table(processed / "seattle_house_features.csv")
                          [house_features.FEATURE_COLUMNS]])
    features = features[~features.index.duplicated()]
    parcels = pd.read_csv(processed / "test_city_parcels.csv", dtype={"zip": str, "property_id": str})
    return sales, features, parcels


def _median_pct(pred, y):
    return round(100 * float(np.median(np.abs(pred - y) / y)), 2)


def _metrics(pred, y) -> Dict:
    return {"n": int(len(y)), "mae": round(float(np.mean(np.abs(pred - y))), 2),
            "median_percent_error": _median_pct(pred, y)}


def self_correcting_ranges(ev: Dict, target: float = train.INTERVAL_TARGET, step: float = ADAPTIVE_STEP) -> Dict:
    """Per city: a range re-sized each month on that city's latest misses, with a self-correcting level.

    Replays the months from the first validation month on: each month the model is retrained on every earlier
    sale (older sales included) and predicts that month, so every miss is on sales the model had not seen. A
    city's range for a month uses only its latest misses from before that month, as many as its calibration
    sales, at the city's current level. After the month the level moves by `step` per sale: up when more than
    20% of that month's sales fell outside, down when fewer (the same rule as Portland).
    """
    masks, X, y, d = ev["masks"], ev["X"], ev["y"], ev["df"]
    date = pd.to_datetime(d["record_date"]).to_numpy()
    month = pd.PeriodIndex(date, freq="M")
    extra = d["_extra"].to_numpy(dtype=bool) if "_extra" in d else np.zeros(len(y), dtype=bool)
    replayed = (month >= month[masks["val"]].min()) & ~extra
    predicted = np.full(len(y), np.nan)
    for mon in sorted(set(month[replayed])):
        now, before = replayed & (month == mon), date < np.datetime64(mon.start_time)
        predicted[now] = ev["make"]().fit(X[before], y[before]).predict(X[now])
    misses = np.abs(y - predicted) / predicted
    city = d["city"].to_numpy()
    out = {}
    for name in sorted(set(city[replayed])):
        n = int((masks["cal"] & (city == name)).sum())
        if n < MIN_CITY_CALIBRATION:
            continue
        order = np.where(replayed & (city == name))[0]
        order = order[np.argsort(date[order], kind="stable")]
        level, inside = target, np.zeros(len(y), dtype=bool)
        for mon in sorted(set(month[order])):
            recent = order[date[order] < np.datetime64(mon.start_time)][-n:]
            if len(recent) < n:
                continue
            now = replayed & (city == name) & (month == mon)
            inside[now] = misses[now] <= train.conformal_quantile(misses[recent], min(max(level, 0.5), 0.999))
            level += step * float(np.sum(target - inside[now]))
        level_now = min(max(level, 0.5), 0.999)
        out[name] = {"range_half_width": train.conformal_quantile(misses[order[-n:]], level_now),
                     "coverage_on_test": float(np.mean(inside[masks["test"] & (city == name)])),
                     "level_now": round(level_now, 4)}
    return out


def evaluate_and_train(sales, features, history, index, parcels=None):
    df, counts = train.with_house_features(sales, features)
    df = sh.add_previous_sale(df, history, index, features)
    counts["with_a_usable_previous_sale"] = int(df["prev_sale_adj_log"].notna().sum())
    columns = tuple(house_features.FEATURE_COLUMNS) + tuple(sh.PREV_COLUMNS)
    older = None
    if parcels is not None:
        # Older sales (since 2015) of these cities' houses, learned from only; the test sales stay the same.
        older = sh.older_sales(history, parcels, pd.to_datetime(sales["record_date"]).min())
        older["record_date"] = older["record_date"].dt.strftime("%Y-%m-%d")
        older, _ = train.with_house_features(older, features)
        older = sh.add_previous_sale(older, history, index, features)
        counts["older_sales_since_%d" % sh.OLDER_SALES_FROM] = int(len(older))
    bundle, report = train.train_sale_model(df, None, columns, extra_train=older)
    if bundle is None:
        raise ValueError("too few sales to train the King County model")
    ev = bundle.pop("_eval")
    masks, test = ev["masks"], ev["masks"]["test"]
    rows = ev["df"][test].reset_index(drop=True)
    y = ev["y"][test]
    pred = ev["test_predictions"]["house_model"]
    fit_seattle = (masks["train"] | masks["val"]) & (ev["df"]["city"] == "Seattle").to_numpy()
    seattle_only = train.house_candidates()[report["chosen_on_validation"]]().fit(ev["X"][fit_seattle], ev["y"][fit_seattle])
    pred_seattle_only = seattle_only.predict(ev["X"][test])
    zillow = sh._index_value(index, rows["zip"], rows["record_date"])
    shared = report["interval"].get("relative_half_width")
    cal = masks["cal"]
    pred_cal = ev["model"].predict(ev["X"][cal])
    y_cal = ev["y"][cal]
    city_cal = ev["df"]["city"].to_numpy()[cal]
    adaptive = self_correcting_ranges(ev)
    per_city = {}
    for city in ["Seattle"] + CITIES:
        m = (rows["city"] == city).to_numpy()
        z = m & np.isfinite(zillow)
        c = city_cal == city
        own = (train.conformal_quantile(np.abs(y_cal[c] - pred_cal[c]) / pred_cal[c], train.INTERVAL_TARGET)
               if c.sum() >= MIN_CITY_CALIBRATION else None)
        fixed = own if own is not None else shared
        a = adaptive.get(city)
        half = a["range_half_width"] if a else fixed
        per_city[city] = {
            "calibration_sales": int(c.sum()),
            "range_half_width": round(half, 4) if half else None,
            "range_sized_on": ("this city's latest misses, self-correcting level %.1f%%" % (100 * a["level_now"])
                               if a else "all calibration sales"),
            "range_coverage_sized_once": (round(float(np.mean(np.abs(y[m] - pred[m]) / pred[m] <= fixed)), 4)
                                          if fixed else None),
            "range_coverage_with_shared_range": (round(float(np.mean(np.abs(y[m] - pred[m]) / pred[m] <= shared)), 4)
                                                 if shared else None),
            "test_sales": int(m.sum()),
            "from": str(rows.loc[m, "record_date"].min())[:10], "to": str(rows.loc[m, "record_date"].max())[:10],
            "king_county_model": _metrics(pred[m], y[m]),
            "seattle_only_model": _metrics(pred_seattle_only[m], y[m]),
            "zillow_zip_value_same_month": _metrics(zillow[z], y[z]),
            "range_coverage_on_test": (round(a["coverage_on_test"], 4) if a else
                                       round(float(np.mean(np.abs(y[m] - pred[m]) / pred[m] <= half)), 4)
                                       if half else None),
        }
    report["row_counts"] = counts
    report["per_city"] = per_city
    return bundle, report


def houses_table(parcels, features, history, index, as_of):
    parcels = parcels.drop_duplicates("property_id")
    table = parcels.merge(features, left_on="property_id", right_index=True, how="inner")
    table = table.dropna(subset=house_features.FEATURE_COLUMNS)
    table = table[table["living_sqft"] > 0]
    prev = sh.latest_previous_sale(table[["property_id", "zip"]], history, index, as_of, features)
    table = table.set_index("property_id").join(prev)
    return table


def render(report: Dict) -> str:
    def money(v):
        return "${:,.0f}".format(v)
    s = report["splits"]
    lines = [
        "# King County model: evaluation report", "",
        "Generated by `python -m pipeline.train_king_county_local`. Do not edit by hand.", "",
        "One model trained on the sales of Seattle and seven other King County cities together, with location, "
        "sale month, the county house record and the house's previous sale. Sales are split by date; each city is "
        "scored on its newest sales, which no model saw.", "",
        "- Sales: %d (%d with a usable previous sale)" % (report["row_counts"]["kept"],
                                                         report["row_counts"]["with_a_usable_previous_sale"]),
        "- Older sales learned from only (since 2015, never in validation, calibration or test): %d"
        % report.get("older_sales_added_to_training", 0),
        "- Test sales: %d, from %s to %s" % (s["test"]["n"], s["test"]["from"], s["test"]["to"]),
        "- Settings chosen on validation: `%s`" % report["chosen_on_validation"],
        "- Houses in both training and test: %d" % report["houses_in_both_training_and_test"],
        "",
        "Median % error is the typical miss: half the houses are closer than this.", "",
        "| City | Test sales | King County model | Model trained on Seattle only | Zillow ZIP value | Range | Range coverage (target 80%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for city, r in report["per_city"].items():
        k, o, z = r["king_county_model"], r["seattle_only_model"], r["zillow_zip_value_same_month"]
        lines.append("| %s | %d | %.1f%% (%s) | %.1f%% (%s) | %.1f%% (%s) | %s | %s |" % (
            city, r["test_sales"], k["median_percent_error"], money(k["mae"]), o["median_percent_error"],
            money(o["mae"]), z["median_percent_error"], money(z["mae"]),
            "plus or minus %.1f%%" % (100 * r["range_half_width"]) if r["range_half_width"] else "n/a",
            "%.1f%%" % (100 * r["range_coverage_on_test"]) if r["range_coverage_on_test"] is not None else "n/a"))
    interval = report["interval"]
    lines += ["", "Each cell is the median % error, with the average dollar error in brackets.", ""]
    if "relative_half_width" in interval:
        lines += ["Price range: each city's range is re-sized each month on that city's latest misses (as many as "
                  "its calibration sales), with a self-correcting level: after each month the level rises if more "
                  "than 20%% of that month's sales fell outside, and falls if fewer (step %g per sale, the step "
                  "chosen for Portland). In a replay the model was retrained each month on every earlier sale, and "
                  "each month's range used only earlier sales. Cities with fewer than %d calibration sales use the "
                  "shared range of plus or minus %.1f%%, which held %.1f%% of all test sales." % (
                      ADAPTIVE_STEP, MIN_CITY_CALIBRATION, 100 * interval["relative_half_width"],
                      100 * interval["measured_coverage_on_test"]), "",
                  "Coverage per city with a range sized once on its own calibration sales: %s. With one shared range "
                  "for every city: %s." % (
                      ", ".join("%s %.1f%%" % (c, 100 * r["range_coverage_sized_once"])
                                for c, r in report["per_city"].items() if r["range_coverage_sized_once"] is not None),
                      ", ".join("%s %.1f%%" % (c, 100 * r["range_coverage_with_shared_range"])
                                for c, r in report["per_city"].items())), ""]
    lines += ["The app serves this model in the seven cities. Seattle keeps its own model, which was slightly "
              "better there (see evaluation.md).", ""]
    return "\n".join(lines)


def main(processed: Path = PROCESSED_DIR, model_dir: Path = REAL_MODEL_DIR, reports: Path = REPORTS_DIR) -> int:
    sales, features, parcels = load(processed)
    history = sh.market_history(RAW_DIR)
    index = sh.zip_index(RAW_DIR, set(sales["zip"]) | set(parcels["zip"]))
    print("Training the King County model on %d sales" % len(sales))
    seattle_parcels = pd.read_csv(processed / "seattle_parcels.csv", dtype={"zip": str, "property_id": str})
    all_parcels = pd.concat([seattle_parcels.assign(city="Seattle"), parcels], ignore_index=True)
    bundle, report = evaluate_and_train(sales, features, history, index, all_parcels)
    zip_table = pd.read_csv(processed / "zip_values.csv", dtype={"zip": str})
    as_of = str(zip_table["zhvi_month"].iloc[0]) + "-01"
    table = houses_table(parcels, features, history, index, as_of)
    cities = []
    names = dict(zip(parcels["city_id"], parcels["city"]))
    for city_id, name in sorted(names.items()):
        r = report["per_city"].get(name)
        if r is None:
            continue
        cities.append({
            "id": city_id, "name": name, "state": "WA", "model": zrel.MODEL_KIND, "per_house_sales": False,
            "role": "local", "test_sales": r["test_sales"],
            "test_mae_usd": r["king_county_model"]["mae"], "zillow_mae_usd": r["zillow_zip_value_same_month"]["mae"],
            "test_median_percent_error": r["king_county_model"]["median_percent_error"],
            "measured_coverage_on_test": r["range_coverage_on_test"],
            "range_half_width": r["range_half_width"],
        })
    keep = {c["id"] for c in cities}
    table = table[table["city_id"].isin(keep)]
    artifact = {
        "local": {"model": bundle["model"], "feature_cols": bundle["feature_cols"], "time_index": bundle["time_index"]},
        "interval": bundle["interval"],
        "cities": cities,
        "zip_cities": zip_cities(parcels[parcels["city_id"].isin(keep)]),
        "houses": table,
        "parcels": table.reset_index()[["property_id", "address", "zip", "lat", "lon"]],
        "sales_from": report["splits"]["train"]["from"], "sales_to": report["splits"]["test"]["to"],
        "previous_sale_month": as_of[:7],
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "synthetic_training_data": False,
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_dir / ARTIFACT_FILE, compress=3)
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "king_county_local_evaluation.json").write_text(json.dumps(report, indent=2, default=str) + "\n",
                                                               encoding="utf-8")
    (ROOT / "docs" / "king_county_local_evaluation.md").write_text(render(report), encoding="utf-8")
    print(render(report))
    print("Saved %s: %d houses in %s." % (model_dir / ARTIFACT_FILE, len(table), ", ".join(c["name"] for c in cities)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
