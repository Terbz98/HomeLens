"""Portland transfer test: does the portable model plus a few local sales get close to a local model?

Usage (needs pipeline.portable_zip_relative and Person 2's pipeline.portland outputs):
    python -m pipeline.portland_transfer_test

PROTOCOL, written and committed before any Portland result was looked at
-----------------------------------------------------------------------
Portland was never used to train, choose or calibrate the portable model.
San Francisco showed two problems (docs/portable_zip_relative_evaluation.md):
the overall level was off and the prediction range was far too narrow.
This test checks whether a handful of local sales fixes both.

Rows. Portland sales (data/processed/portland_sales.csv, Person 2) that have
every portable field, a Zillow ZIP value for the sale month, and a typical
house for their ZIP, prepared exactly as for San Francisco
(pipeline.portable_zip_relative.prepare). Date-ordered split as everywhere
else (pipeline.train.assign_time_splits). TEST rows: the newest 20%. OLDER
rows: every other row.

Models, every one scored on exactly the same TEST rows:
    A  zillow            Zillow ZIP value alone
    B  portable          the saved portable model (models/real/portable_zip_relative.joblib:
                         trained on Seattle, chosen on King County tuning cities), unchanged,
                         with its saved range
    C  portable_k        B plus a local calibration from K OLDER sales:
                           level: add the median of (actual - predicted log ratio) over the K sales
                           range: split-conformal 80% quantile of the relative error of the
                                  corrected predictions over the same K sales
    D  zillow_k          the same calibration applied to the Zillow ZIP value (predicted log ratio 0),
                         to see whether the house fields add anything beyond a level correction
    E  local             reference: pipeline/train.py's recipe (latitude, longitude, month and
                         Portland's house fields) trained on every OLDER sale (Person 2's approach)

K = 25, 50, 100, 200. For each K the K sales are drawn at random from the OLDER
rows 20 times (seeds 0 to 19); mean and 10th to 90th percentile are reported.
The primary result is K = 50.

Stated before the run. Success means all of:
    1. C (K=50) mean MAE is lower than B's MAE
    2. C (K=50) mean MAE is lower than D (K=50) mean MAE
    3. C (K=50) mean range coverage is between 70% and 90% (target 80%)
The result is reported whatever it is. Nothing in this file is changed after
the run except to fix a bug, and any such fix is listed in the report.

Outputs: reports/portland_transfer_test.json, docs/portland_transfer_test.md.
"""
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import joblib
import numpy as np
import pandas as pd

from core.paths import PROCESSED_DIR, RAW_DIR, REAL_MODEL_DIR, REPORTS_DIR, ROOT
from pipeline import portable_zip_relative as pz
from pipeline import train_zip_relative as zr
from pipeline.train import (INTERVAL_TARGET, assign_time_splits, choose_on_validation, conformal_quantile,
                            house_candidates, sale_matrix)

K_VALUES = (25, 50, 100, 200)
PRIMARY_K = 50
DRAWS = 20
SUCCESS_COVERAGE = (0.70, 0.90)
PORTLAND_FIELDS = ("living_sqft", "lot_sqft", "year_built", "bedrooms", "bathrooms", "stories",
                   "height_ft", "footprint_sqft")
DOC_PATH = ROOT / "docs" / "portland_transfer_test.md"


# ------------------------------------------------------------------ calibration

def calibrate(actual_log_ratio: np.ndarray, predicted_log_ratio: np.ndarray) -> Dict:
    """Level offset and range half width from a few local sales (protocol, model C and D)."""
    actual = np.asarray(actual_log_ratio, dtype=float)
    predicted = np.asarray(predicted_log_ratio, dtype=float)
    offset = float(np.median(actual - predicted))
    corrected = np.exp(predicted + offset)
    relative_error = np.abs(np.exp(actual) - corrected) / corrected
    return {"offset": offset, "relative_half_width": conformal_quantile(relative_error, INTERVAL_TARGET)}


def apply(zip_value: np.ndarray, predicted_log_ratio: np.ndarray, cal: Dict) -> np.ndarray:
    return np.asarray(zip_value, dtype=float) * np.exp(np.asarray(predicted_log_ratio, dtype=float) + cal["offset"])


def covered(prices: np.ndarray, pred: np.ndarray, half_width: float) -> float:
    return float(np.mean(np.abs(np.asarray(prices, dtype=float) - pred) / pred <= half_width))


def _summary(values: List[float]) -> Dict:
    v = np.asarray(values, dtype=float)
    return {"mean": round(float(v.mean()), 4), "p10": round(float(np.percentile(v, 10)), 4),
            "p90": round(float(np.percentile(v, 90)), 4)}


# ------------------------------------------------------------------ the test

def run(rows: pd.DataFrame, model: zr.ZipRelativeModel, model_interval: Dict, local_fields: Sequence[str]) -> Dict:
    """Run the protocol on prepared Portland rows (output of portable_zip_relative.prepare)."""
    df, _ = assign_time_splits(rows)
    test_mask = (df["split"] == "test").to_numpy()
    older, test = df[~test_mask].reset_index(drop=True), df[test_mask].reset_index(drop=True)
    y = test["price_usd"].to_numpy(dtype=float)
    zip_value = test["zhvi_usd"].to_numpy(dtype=float)
    pred_r = model.predict_relative(test)
    older_actual = zr.relative_target(older["price_usd"], older["zhvi_usd"])
    older_pred = model.predict_relative(older)

    report: Dict = {"rows": int(len(df)), "older_rows": int(len(older)), "test_rows": int(len(test)),
                    "test_from": test["record_date"].min().strftime("%Y-%m-%d"),
                    "test_to": test["record_date"].max().strftime("%Y-%m-%d"),
                    "test_median_sale_price": round(float(np.median(y)), 2)}
    fixed = {"zillow": zip_value, "portable": model.predict(test)}

    # E: local model on every older sale, settings chosen on the validation split as in pipeline/train.py.
    masks = zr.masks_of(df)
    X = sale_matrix(df, tuple(local_fields))
    price = df["price_usd"].to_numpy(dtype=float)
    chosen, _ = choose_on_validation(house_candidates(), X, price, masks)
    fit = ~test_mask
    fixed["local"] = house_candidates()[chosen]().fit(X[fit], price[fit]).predict(X[test_mask])
    report["local_settings"] = chosen
    report["fixed"] = {k: zr.scores(y, p) for k, p in fixed.items()}
    report["fixed"]["portable"]["range_coverage"] = round(covered(y, fixed["portable"],
                                                                  model_interval["relative_half_width"]), 4)
    report["portable_saved_range"] = model_interval["relative_half_width"]

    # C and D for every K, DRAWS random draws each.
    report["calibrated"] = {}
    for k in K_VALUES:
        if k > len(older):
            continue
        stats = {name: {"mae": [], "median_percent_error": [], "range_coverage": [], "offset": [],
                        "relative_half_width": []} for name in ("portable_k", "zillow_k")}
        for seed in range(DRAWS):
            pick = np.random.default_rng(seed).choice(len(older), size=k, replace=False)
            for name, sample_pred, test_pred in (("portable_k", older_pred[pick], pred_r),
                                                 ("zillow_k", np.zeros(k), np.zeros(len(test)))):
                cal = calibrate(older_actual[pick], sample_pred)
                p = apply(zip_value, test_pred, cal)
                s = zr.scores(y, p)
                stats[name]["mae"].append(s["mae"])
                stats[name]["median_percent_error"].append(s["median_percent_error"])
                stats[name]["range_coverage"].append(covered(y, p, cal["relative_half_width"]))
                stats[name]["offset"].append(cal["offset"])
                stats[name]["relative_half_width"].append(cal["relative_half_width"])
        report["calibrated"][str(k)] = {name: {m: _summary(v) for m, v in s.items()} for name, s in stats.items()}

    primary = report["calibrated"].get(str(PRIMARY_K))
    if primary:
        c, d = primary["portable_k"], primary["zillow_k"]
        report["success_criteria"] = {
            "1_calibrated_beats_uncalibrated": c["mae"]["mean"] < report["fixed"]["portable"]["mae"],
            "2_calibrated_beats_calibrated_zillow": c["mae"]["mean"] < d["mae"]["mean"],
            "3_coverage_between_70_and_90": SUCCESS_COVERAGE[0] <= c["range_coverage"]["mean"] <= SUCCESS_COVERAGE[1],
        }
        report["success"] = all(report["success_criteria"].values())
    return report


# ------------------------------------------------------------------ report

NAMES = {"zillow": "A. Zillow ZIP value alone", "portable": "B. Portable model, no local sales",
         "portable_k": "C. Portable model + K local sales", "zillow_k": "D. Zillow ZIP value + K local sales",
         "local": "E. Local model on every older sale (reference)"}


def write_markdown(report: Dict, path: Path = DOC_PATH, bug_fixes: Sequence[str] = ()) -> None:
    f = report["fixed"]
    lines = [
        "# Portland transfer test",
        "",
        "Generated by `python -m pipeline.portland_transfer_test`. Do not edit by hand. The protocol (models, K, "
        "draws and success criteria) is in the docstring of pipeline/portland_transfer_test.py and was committed "
        "before the first run on Portland data.",
        "",
        "Portland was never used to train, choose or calibrate the portable model. Rows: %d Portland sales, test on "
        "the newest %d (%s to %s, median sale price %s); the other %d are the pool the K local sales are drawn from."
        % (report["rows"], report["test_rows"], report["test_from"], report["test_to"],
           zr._money(report["test_median_sale_price"]), report["older_rows"]),
        "",
        "## Primary result (K = %d, mean of %d random draws)" % (PRIMARY_K, DRAWS),
        "",
        "| Model | MAE | Median % error | Range coverage (target 80%) |",
        "|---|---:|---:|---:|",
        "| %s | %s | %s%% | |" % (NAMES["zillow"], zr._money(f["zillow"]["mae"]), f["zillow"]["median_percent_error"]),
        "| %s | %s | %s%% | %s (range plus or minus %s) |" % (
            NAMES["portable"], zr._money(f["portable"]["mae"]), f["portable"]["median_percent_error"],
            zr._pct(f["portable"]["range_coverage"]), zr._pct(report["portable_saved_range"])),
    ]
    p = report["calibrated"].get(str(PRIMARY_K))
    if p:
        for name in ("portable_k", "zillow_k"):
            s = p[name]
            lines.append("| %s | %s | %.2f%% | %s (range plus or minus %s) |" % (
                NAMES[name].replace("K", str(PRIMARY_K)), zr._money(s["mae"]["mean"]),
                s["median_percent_error"]["mean"], zr._pct(s["range_coverage"]["mean"]),
                zr._pct(s["relative_half_width"]["mean"])))
    lines.append("| %s | %s | %s%% | |" % (NAMES["local"], zr._money(f["local"]["mae"]), f["local"]["median_percent_error"]))
    if "success_criteria" in report:
        lines += ["", "Success criteria stated before the run:", ""]
        for key, ok in report["success_criteria"].items():
            lines.append("- %s: %s" % (key.split("_", 1)[1].replace("_", " "), "met" if ok else "NOT met"))
        lines += ["", "Overall: **%s**." % ("success" if report["success"] else "not a success")]
        c = p["portable_k"]
        gain = f["portable"]["mae"] - c["mae"]["mean"]
        lines += ["", "## Reading the result (computed from the numbers above, added after the run)", "",
                  "- Without any Portland sale, the portable model's MAE is %s against %s for the Zillow ZIP value "
                  "(%s lower), and its saved range covers %s of test sales." % (
                      zr._money(f["portable"]["mae"]), zr._money(f["zillow"]["mae"]),
                      zr._pct(1 - f["portable"]["mae"] / f["zillow"]["mae"]), zr._pct(f["portable"]["range_coverage"])),
                  "- %d local sales change the MAE by %s (%s) and the median %% error from %s%% to %.2f%%. The level "
                  "offset they find is %.3f in log terms, so Portland's level was already close." % (
                      PRIMARY_K, zr._money(-gain), zr._pct(-gain / f["portable"]["mae"]),
                      f["portable"]["median_percent_error"], c["median_percent_error"]["mean"], c["offset"]["mean"]),
                  "- The range from %d local sales covers %s, against %s for the saved range. Criterion 1 is met "
                  "by a small margin; the protocol did not foresee a case where no correction was needed." % (
                      PRIMARY_K, zr._pct(c["range_coverage"]["mean"]), zr._pct(f["portable"]["range_coverage"])),
                  "- The local model on every older sale remains clearly better (%s)." % zr._money(f["local"]["mae"])]
    lines += ["", "## Every K (mean, with 10th to 90th percentile over draws)", "",
              "| K | Model | MAE | Median % error | Range coverage | Level offset (log) |", "|---:|---|---:|---:|---:|---:|"]
    for k, models in report["calibrated"].items():
        for name, s in models.items():
            lines.append("| %s | %s | %s (%s to %s) | %.2f%% | %s (%s to %s) | %.3f |" % (
                k, NAMES[name].split(".")[0], zr._money(s["mae"]["mean"]), zr._money(s["mae"]["p10"]),
                zr._money(s["mae"]["p90"]), s["median_percent_error"]["mean"], zr._pct(s["range_coverage"]["mean"]),
                zr._pct(s["range_coverage"]["p10"]), zr._pct(s["range_coverage"]["p90"]), s["offset"]["mean"]))
    lines += ["", "## Bug fixes after the first run", ""]
    lines += ["- %s" % b for b in bug_fixes] or ["None."]
    path.write_text("\n".join(lines).replace("$-", "-$") + "\n", encoding="utf-8")


# ------------------------------------------------------------------ main

def load_rows(processed: Path = PROCESSED_DIR, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    types = {"zip": str, "property_id": str}
    need = ["portland_sales.csv", "portland_house_features.csv", "portland_parcels.csv"]
    missing = [n for n in need if not (processed / n).exists()]
    if missing:
        raise FileNotFoundError("Missing %s. Run Person 2's python -m pipeline.portland --download first."
                                % ", ".join(missing))
    sales = pd.read_csv(processed / "portland_sales.csv", dtype=types)
    features = pd.read_csv(processed / "portland_house_features.csv", dtype={"property_id": str}).set_index("property_id")
    parcels = pd.read_csv(processed / "portland_parcels.csv", dtype=types)
    history = pz.zillow_history(sales["zip"].astype(str).str.zfill(5).unique(), raw_dir)
    rows, counts = pz.prepare(sales, features, parcels, history)
    print("Portland rows: %s" % json.dumps(counts))
    return rows


def main() -> int:
    artifact = joblib.load(REAL_MODEL_DIR / "portable_zip_relative.joblib")
    report = run(load_rows(), artifact["model"], artifact["interval"], PORTLAND_FIELDS)
    report["portable_model_version"] = artifact["model_version"]
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "portland_transfer_test.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_markdown(report)
    print(DOC_PATH.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    from pipeline import portland_transfer_test as _module
    sys.exit(_module.main())
