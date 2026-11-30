"""The ZIP-relative model on house fields every county publishes, tested in San Francisco.

Usage (after pipeline.build_dataset, pipeline.king_county_cities and pipeline.san_francisco):
    python -m pipeline.portable_zip_relative

Why
---
pipeline/train_zip_relative.py measures a house against the typical house of
its ZIP and its neighbours, and adds the ZIP's Zillow value. It uses King
County's full house record, including building grade, condition, view and
waterfront. San Francisco's assessor roll (pipeline/san_francisco.py) has
none of those, and other counties differ again. This version uses only
PORTABLE_COLUMNS, which King County and San Francisco both publish, so it can
be used in either.

Evaluation
----------
Trained on Seattle only. As in train_zip_relative.py, the input set and the
prediction range are chosen on the King County tuning cities. Then it is
scored once on:
    King County final test cities   same rows as train_zip_relative.py, also scored with the
                                    full-record model, to show what the missing fields cost
    San Francisco                   another state and another county's records. Sale prices
                                    come from pipeline/san_francisco.py (Person 1's data)
On San Francisco the reference is a model trained on San Francisco's own
older sales (location, month and its house record), which is the kind of
model a city with local sale prices can have.

Outputs: models/real/portable_zip_relative.joblib,
reports/portable_zip_relative_evaluation.json, docs/portable_zip_relative_evaluation.md.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from core import house_features
from core.features import to_xyz_km
from core.paths import PROCESSED_DIR, RAW_DIR, REAL_MODEL_DIR, REPORTS_DIR, ROOT
from pipeline import train
from pipeline import train_zip_relative as zr
from pipeline.train import (INTERVAL_TARGET, SPLIT_NAMES, assign_time_splits, choose_on_validation,
                            error_metrics, house_candidates, sale_matrix, with_house_features)

MODEL_VERSION_PREFIX = "homelens-portable-zip-relative"
ZILLOW_ZIP_FILE = "Zip_zhvi_uc_sfr_tier_0.33_0.67_sm_sa_month.csv"

# Fields both King County (core/house_features.py) and San Francisco (pipeline/san_francisco.py) publish.
PORTABLE_COLUMNS = ("living_sqft", "lot_sqft", "year_built", "bedrooms", "bathrooms", "stories")
TYPICAL = ("living_sqft", "lot_sqft", "year_built", "bedrooms", "bathrooms")
NEIGHBORS_K = zr.NEIGHBORS_K
MIN_PARCELS_PER_ZIP = zr.MIN_PARCELS_PER_ZIP


def _names(prefix: str) -> Tuple[str, ...]:
    return ("%s_log_living_sqft" % prefix, "%s_log_lot_sqft" % prefix,
            *("%s_%s" % (prefix, c) for c in ("year_built", "bedrooms", "bathrooms")))


ZIP_RELATIVE = _names("prel")
NEIGHBOR_RELATIVE = _names("pnb")
ZIP_LEVEL = zr.ZIP_LEVEL

COMPARISON_VARIANTS: Dict[str, Tuple[str, ...]] = {
    "portable_record": PORTABLE_COLUMNS,
    "portable_record_and_zip_level": PORTABLE_COLUMNS + (ZIP_LEVEL,),
}
SERVED_VARIANTS: Dict[str, Tuple[str, ...]] = {
    "portable_vs_zip_typical": ZIP_RELATIVE + ("stories",),
    "portable_vs_zip_typical_and_zip_level": ZIP_RELATIVE + ("stories", ZIP_LEVEL),
    "portable_vs_neighbors_and_zip_level": NEIGHBOR_RELATIVE + ("stories", ZIP_LEVEL),
    "portable_vs_zip_and_neighbors_and_zip_level": ZIP_RELATIVE + NEIGHBOR_RELATIVE + ("stories", ZIP_LEVEL),
}
VARIANTS: Dict[str, Tuple[str, ...]] = {**COMPARISON_VARIANTS, **SERVED_VARIANTS}
FULL_RECORD_KEY = "full_king_county_record_model"
DOC_PATH = ROOT / "docs" / "portable_zip_relative_evaluation.md"


# ------------------------------------------------------------------ inputs

def zillow_history(zips: Sequence[str], raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Every month of Zillow's ZIP home value for the given ZIPs (zip, month 'YYYY-MM', zhvi_usd)."""
    path = raw_dir / "zillow" / ZILLOW_ZIP_FILE
    header = pd.read_csv(path, nrows=0).columns.tolist()
    months = [c for c in header if c[:4].isdigit()]
    table = pd.read_csv(path, usecols=["RegionName", *months], dtype={"RegionName": str})
    table["zip"] = table["RegionName"].str.zfill(5)
    table = table[table["zip"].isin(set(zips))]
    out = table.melt(id_vars=["zip"], value_vars=months, var_name="month", value_name="zhvi_usd")
    out["month"] = out["month"].str[:7]
    return out.dropna(subset=["zhvi_usd"]).reset_index(drop=True)


def zip_typical(features: pd.DataFrame, parcels: pd.DataFrame) -> pd.DataFrame:
    zips = parcels.drop_duplicates("property_id").set_index("property_id")["zip"].astype(str).str.zfill(5)
    table = features[list(TYPICAL)].join(zips, how="inner").dropna()
    grouped = table.groupby("zip")
    typical = grouped[list(TYPICAL)].median()
    typical["parcels"] = grouped.size()
    return typical[typical["parcels"] >= MIN_PARCELS_PER_ZIP]


def _relative(out: pd.DataFrame, typical: Dict[str, np.ndarray], prefix: str) -> None:
    v = lambda c: out[c].to_numpy(dtype=float)
    out[prefix + "_log_living_sqft"] = np.log(np.maximum(v("living_sqft"), 1) / np.maximum(typical["living_sqft"], 1))
    out[prefix + "_log_lot_sqft"] = np.log(np.maximum(v("lot_sqft"), 1) / np.maximum(typical["lot_sqft"], 1))
    for c in ("year_built", "bedrooms", "bathrooms"):
        out[prefix + "_" + c] = v(c) - typical[c]


def neighbor_medians(df: pd.DataFrame, features: pd.DataFrame, parcels: pd.DataFrame,
                     k: int = NEIGHBORS_K) -> Dict[str, np.ndarray]:
    """Median of TYPICAL over the k nearest parcels, never counting the house itself."""
    pos = parcels.drop_duplicates("property_id").set_index("property_id")[["lat", "lon"]]
    table = features[list(TYPICAL)].join(pos, how="inner").dropna()
    if len(table) <= k:
        raise ValueError("Need more than %d parcels with a house record and a position" % k)
    index = NearestNeighbors(n_neighbors=k + 1).fit(to_xyz_km(table[["lat", "lon"]].to_numpy(dtype=float)))
    _, idx = index.kneighbors(to_xyz_km(df[["lat", "lon"]].to_numpy(dtype=float)))
    values = table[list(TYPICAL)].to_numpy(dtype=float)[idx]
    is_self = table.index.to_numpy()[idx] == df["property_id"].to_numpy()[:, None]
    drop = is_self.copy()
    drop[~is_self.any(axis=1), -1] = True
    values[drop] = np.nan
    medians = np.nanmedian(values, axis=1)
    return {c: medians[:, i] for i, c in enumerate(TYPICAL)}


def prepare(sales: pd.DataFrame, features: pd.DataFrame, parcels: pd.DataFrame,
            zhvi_history: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """Sales that already carry PORTABLE_COLUMNS, plus the ZIP value and the typical-house comparisons.

    `features` (every parcel's current record) and `parcels` give the typical houses; the sale's own
    fields come from the sale row.
    """
    counts = {"sales": int(len(sales))}
    df = sales.dropna(subset=list(PORTABLE_COLUMNS))
    df = df[(df["living_sqft"] > 0) & (df["lot_sqft"] > 0)]
    counts["with_every_portable_field"] = int(len(df))
    df, _ = zr.attach_zip_value(df, zhvi_history)
    counts["with_a_zillow_zip_value"] = int(len(df))
    typical = zip_typical(features, parcels)
    t = typical.reindex(df["zip"].astype(str).str.zfill(5))
    keep = t["parcels"].notna().to_numpy()
    df, t = df[keep].reset_index(drop=True), t[keep]
    _relative(df, {c: t[c].to_numpy(dtype=float) for c in TYPICAL}, "prel")
    _relative(df, neighbor_medians(df, features, parcels), "pnb")
    counts["kept"] = int(len(df))
    return df, counts


def king_county_sales(sales: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """King County sales with the house record, using pipeline/train.py's built-or-renovated-after-sale rule."""
    df, _ = with_house_features(sales, features)
    return df


# ------------------------------------------------------------------ models

def fit_variants(df: pd.DataFrame, masks: Dict[str, np.ndarray], variants: Dict[str, Tuple[str, ...]]
                 ) -> Tuple[Dict[str, zr.ZipRelativeModel], Dict[str, str]]:
    """Per input set: tree settings chosen on the Seattle validation split, refit on train + val."""
    y = df["price_usd"].to_numpy(dtype=float)
    fit = masks["train"] | masks["val"]
    models, settings = {}, {}
    for variant, cols in variants.items():
        val = {}
        for name, make in zr.regressor_candidates().items():
            m = zr.ZipRelativeModel(make(), cols).fit(df[masks["train"]], y[masks["train"]])
            val[name] = error_metrics(y[masks["val"]], m.predict(df[masks["val"]]))["mae"]
        settings[variant] = min(val, key=val.get)
        models[variant] = zr.ZipRelativeModel(zr.regressor_candidates()[settings[variant]](), cols).fit(df[fit], y[fit])
    return models, settings


def local_reference(df: pd.DataFrame, cols: Sequence[str]) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """A model trained on this city's own older sales (location, month, its house record), scored on its test split."""
    masks = zr.masks_of(df)
    if int((masks["train"] | masks["val"]).sum()) < train.MIN_SALE_ROWS or not masks["val"].any():
        return None, None
    X = sale_matrix(df, tuple(cols))
    y = df["price_usd"].to_numpy(dtype=float)
    chosen, _ = choose_on_validation(house_candidates(), X, y, masks)
    fit = masks["train"] | masks["val"]
    model = house_candidates()[chosen]().fit(X[fit], y[fit])
    return model.predict(X[masks["test"]]), chosen


def _newest(df: pd.DataFrame) -> pd.DataFrame:
    split_df, _ = assign_time_splits(df)
    return split_df


def score_city(name: str, role: str, split_df: pd.DataFrame, models: Dict[str, zr.ZipRelativeModel], chosen: str,
               interval: Optional[Dict], extra: Dict[str, np.ndarray], local_cols: Sequence[str]) -> Dict:
    masks = zr.masks_of(split_df)
    test = split_df[masks["test"]]
    y = test["price_usd"].to_numpy(dtype=float)
    preds = {"zillow_zip_value": test["zhvi_usd"].to_numpy(dtype=float)}
    for variant, model in models.items():
        preds[variant] = model.predict(test)
    preds.update(extra)
    local, local_settings = local_reference(split_df, local_cols)
    if local is not None:
        preds["local_house_model_reference"] = local
    report = {"city": name, "role": role, "splits": zr.split_summary(split_df, masks),
              "test_median_sale_price": round(float(np.median(y)), 2) if len(y) else None,
              "test_rows": {k: zr.scores(y, p) for k, p in preds.items()},
              "local_reference_settings": local_settings,
              "chosen_vs_zillow": zr.versus(y, preds["zillow_zip_value"], preds[chosen], test["zip"].to_numpy()),
              "interval_coverage": zr.coverage(y, preds[chosen], interval)}
    if FULL_RECORD_KEY in preds:
        report["chosen_vs_full_record"] = zr.versus(y, preds[FULL_RECORD_KEY], preds[chosen], test["zip"].to_numpy())
    return report


def full_record_predictions(city_full: pd.DataFrame, test: pd.DataFrame, model: zr.ZipRelativeModel) -> np.ndarray:
    """The full-record model's estimate for each test row (NaN where its inputs are missing)."""
    keyed = city_full.assign(_pred=model.predict(city_full)).drop_duplicates(["property_id", "record_date"])
    keyed["record_date"] = pd.to_datetime(keyed["record_date"])
    merged = test[["property_id", "record_date"]].merge(keyed[["property_id", "record_date", "_pred"]],
                                                         on=["property_id", "record_date"], how="left")
    return merged["_pred"].to_numpy(dtype=float)


def evaluate(data: Dict, tuning_cities: Sequence[str] = zr.TUNING_CITIES) -> Tuple[Dict, Dict]:
    """Train on Seattle, choose on the tuning cities, score the King County final cities and San Francisco."""
    report: Dict = {"portable_columns": list(PORTABLE_COLUMNS), "input_sets": {k: list(v) for k, v in VARIANTS.items()},
                    "served_input_sets": list(SERVED_VARIANTS), "trained_on": "Seattle sales only"}

    # Seattle, portable fields.
    sea_sales = king_county_sales(data["seattle_sales"], data["seattle_features"])
    sea, report["seattle_rows"] = prepare(sea_sales, data["seattle_features"], data["seattle_parcels"],
                                          data["kc_history"])
    sea, _ = assign_time_splits(sea)
    masks = zr.masks_of(sea)
    report["seattle_splits"] = zr.split_summary(sea, masks)
    models, settings = fit_variants(sea, masks, VARIANTS)
    report["settings_chosen_per_input_set"] = settings

    # The full-record model of train_zip_relative.py, same Seattle split, for comparison.
    sea_full, _ = zr.prepare(data["seattle_sales"], data["seattle_features"], data["seattle_parcels"], data["kc_history"])
    sea_full, _ = assign_time_splits(sea_full)
    full_variant = "house_vs_zip_and_neighbors_and_zip_level"
    full_models, full_settings = fit_variants(sea_full, zr.masks_of(sea_full), {full_variant: zr.VARIANTS[full_variant]})
    full_model = full_models[full_variant]
    report["full_record_model"] = {"input_set": full_variant, "settings": full_settings[full_variant]}

    # King County test cities.
    kc_sales = king_county_sales(data["test_sales"], data["test_features"])
    kc, report["king_county_rows"] = prepare(kc_sales, data["test_features"], data["test_parcels"], data["kc_history"])
    kc_full, _ = zr.prepare(data["test_sales"], data["test_features"], data["test_parcels"], data["kc_history"])
    cities = {n: _newest(g.reset_index(drop=True)) for n, g in sorted(kc.groupby("city")) if len(g) >= zr.MIN_CITY_SALES}
    tuning = [c for c in cities if c in set(tuning_cities)]
    final = [c for c in cities if c not in set(tuning_cities)]
    report["tuning_cities"], report["final_test_cities"] = tuning, final

    tuning_rows = pd.concat([cities[c][cities[c]["split"] == "test"] for c in tuning], ignore_index=True)
    y_tune = tuning_rows["price_usd"].to_numpy(dtype=float)
    tuning_mae = {v: error_metrics(y_tune, models[v].predict(tuning_rows))["mae"] for v in VARIANTS}
    chosen = min(SERVED_VARIANTS, key=tuning_mae.get)
    interval = zr.conformal_interval(y_tune, models[chosen].predict(tuning_rows),
                                     "tuning cities' newest sales: " + ", ".join(tuning))
    report.update({"tuning_mae_per_input_set": tuning_mae, "tuning_rows": int(len(tuning_rows)),
                   "chosen": chosen, "interval": interval})

    report["cities"] = {}
    kc_local_cols = tuple(house_features.FEATURE_COLUMNS)
    for name in final + tuning:
        split_df = cities[name]
        test = split_df[split_df["split"] == "test"]
        full = full_record_predictions(kc_full[kc_full["city"] == name], test, full_model)
        have = np.isfinite(full)
        role = "tuning" if name in tuning else "final_test"
        # Score on rows where both models have inputs, so they are compared on the same houses.
        if not have.all():
            split_df = pd.concat([split_df[split_df["split"] != "test"], test[have]], ignore_index=True)
            full = full[have]
        report["cities"][name] = score_city(name, role, split_df, models, chosen, interval,
                                            {FULL_RECORD_KEY: full}, kc_local_cols)
        report["cities"][name]["rows_dropped_without_full_record"] = int((~have).sum())
    report["all_final_test_cities"] = zr.pooled({c: report["cities"][c] for c in final})

    # San Francisco: another state, another county's records.
    sf_sales = data["sf_sales"]
    sf_history = zillow_history(sf_sales["zip"].astype(str).str.zfill(5).unique(), data["raw_dir"])
    sf, report["san_francisco_rows"] = prepare(sf_sales, data["sf_features"], data["sf_parcels"], sf_history)
    if len(sf) >= train.MIN_SALE_ROWS:
        sf_split = _newest(sf)
        report["san_francisco"] = score_city("San Francisco", "final_test", sf_split, models, chosen, interval, {},
                                             data["sf_local_cols"])
        report["san_francisco_all_sales"] = {
            "zillow_zip_value": zr.scores(sf["price_usd"], sf["zhvi_usd"]),
            chosen: zr.scores(sf["price_usd"], models[chosen].predict(sf)),
            "interval_coverage": zr.coverage(sf["price_usd"].to_numpy(dtype=float), models[chosen].predict(sf), interval),
        }
        # Diagnosis only (nothing below changes the model): how far sales sit from the ZIP value, by year,
        # against what the model predicts, and how widely they spread compared with Seattle.
        sf_true = zr.relative_target(sf["price_usd"], sf["zhvi_usd"])
        sf_pred = models[chosen].predict_relative(sf)
        by_year = {}
        years = pd.to_datetime(sf["record_date"]).dt.year.to_numpy()
        for year in sorted(set(years)):
            g = years == year
            by_year[str(year)] = {"n": int(g.sum()),
                                  "zillow_mae": error_metrics(sf["price_usd"][g], sf["zhvi_usd"][g])["mae"],
                                  "chosen_mae": error_metrics(sf["price_usd"][g], models[chosen].predict(sf[g]))["mae"],
                                  "median_log_ratio_actual": round(float(np.median(sf_true[g])), 3),
                                  "median_log_ratio_predicted": round(float(np.median(sf_pred[g])), 3)}
        report["san_francisco_by_sale_year"] = by_year
        sea_true = zr.relative_target(sea["price_usd"], sea["zhvi_usd"])
        spread = lambda r: [round(float(q), 3) for q in np.percentile(r, [5, 50, 95])]
        report["log_ratio_spread_5_50_95"] = {"seattle": spread(sea_true), "san_francisco": spread(sf_true),
                                              "san_francisco_predicted": spread(sf_pred)}
    else:
        report["san_francisco"] = {"status": "too_few_sales", "sales": int(len(sf))}

    # Served model: refit on every Seattle sale.
    served = zr.ZipRelativeModel(zr.regressor_candidates()[settings[chosen]](), VARIANTS[chosen]).fit(
        sea, sea["price_usd"].to_numpy(dtype=float))
    stamp = datetime.now(timezone.utc)
    artifact = {"model": served, "input_set": chosen, "feature_cols": list(VARIANTS[chosen]),
                "portable_columns": list(PORTABLE_COLUMNS), "neighbors_k": NEIGHBORS_K, "interval": interval,
                "model_version": "%s-%s" % (MODEL_VERSION_PREFIX, stamp.strftime("%Y%m%d")),
                "trained_utc": stamp.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "note": "Refit on every Seattle sale. Inputs are made by pipeline.portable_zip_relative.prepare()."}
    report["model_version"], report["trained_utc"] = artifact["model_version"], artifact["trained_utc"]
    return artifact, report


# ------------------------------------------------------------------ report

LABELS = {
    "zillow_zip_value": "Zillow ZIP value alone (area average)",
    "portable_record": "Portable, raw fields (comparison)",
    "portable_record_and_zip_level": "Portable, raw fields + ZIP value level (comparison)",
    "portable_vs_zip_typical": "Portable, vs ZIP typical house",
    "portable_vs_zip_typical_and_zip_level": "Portable, vs ZIP typical house + ZIP value level",
    "portable_vs_neighbors_and_zip_level": "Portable, vs %d nearest houses + ZIP value level" % NEIGHBORS_K,
    "portable_vs_zip_and_neighbors_and_zip_level": "Portable, vs ZIP and nearest houses + ZIP value level",
    FULL_RECORD_KEY: "Full King County record model (train_zip_relative.py)",
    "local_house_model_reference": "Local house model (reference, trained on this city's own sales)",
}


def _label(key: str, chosen: str) -> str:
    text = LABELS.get(key, key)
    return "**%s (chosen)**" % text if key == chosen else text


def _table(rows: Dict[str, Dict], chosen: str) -> List[str]:
    lines = ["| Model | Rows | MAE | RMSE | Median % error |", "|---|---:|---:|---:|---:|"]
    for key, s in rows.items():
        lines.append("| %s | %d | %s | %s | %s%% |" % (_label(key, chosen), s["n"], zr._money(s["mae"]),
                                                     zr._money(s["rmse"]), s["median_percent_error"]))
    return lines


def _city(name: str, city: Dict, chosen: str) -> List[str]:
    t = city["splits"]["test"]
    lines = ["", "### %s" % name, "", "Test rows: %d sales, %s to %s. Median sale price %s." % (
        t["n"], t["from"], t["to"], zr._money(city["test_median_sale_price"])), ""]
    lines += _table(city["test_rows"], chosen)
    v = city["chosen_vs_zillow"]
    lines += ["", "Chosen model versus Zillow ZIP value: MAE lowered by %s, 95%% range %s to %s (whole ZIPs "
              "resampled): %s." % (zr._money(v["mae_lowered_by_usd"]), zr._money(v["range_95_usd"][0]),
                                   zr._money(v["range_95_usd"][1]), v["verdict"])]
    if "chosen_vs_full_record" in city:
        f = city["chosen_vs_full_record"]
        lines.append("Chosen model versus the full-record model: MAE lowered by %s: %s." % (
            zr._money(f["mae_lowered_by_usd"]), f["verdict"]))
    lines.append("Range coverage (target %d%%): %s." % (100 * INTERVAL_TARGET, zr._pct(city["interval_coverage"])))
    return lines


def write_markdown(report: Dict, path: Path = DOC_PATH) -> None:
    chosen = report["chosen"]
    iv = report["interval"] or {}
    lines = [
        "# Portable ZIP-relative model: evaluation report",
        "",
        "Generated by `python -m pipeline.portable_zip_relative`. Do not edit by hand.",
        "",
        "- Model version: `%s`, trained (UTC) %s" % (report["model_version"], report["trained_utc"]),
        "- House fields used, the ones King County and San Francisco both publish: %s."
        % ", ".join(report["portable_columns"]),
        "- Trained on Seattle sales only. Input set and range chosen on the King County tuning cities (%s): `%s`."
        % (", ".join(report["tuning_cities"]), chosen),
        "- Prediction range: plus or minus %s, target coverage %d%%." % (zr._pct(iv.get("relative_half_width")),
                                                                        100 * INTERVAL_TARGET),
        "",
        "## San Francisco (another state, never used for any choice)",
        "",
    ]
    sf = report["san_francisco"]
    if sf.get("status") == "too_few_sales":
        lines.append("Only %d usable sales, not reported." % sf["sales"])
    else:
        lines += ["Sale prices from pipeline/san_francisco.py. Each sale uses the assessor roll of the year before "
                  "the sale. Rows: %s." % json.dumps(report["san_francisco_rows"])]
        lines += _city("San Francisco, newest 20% of sales", sf, chosen)
        alls = report["san_francisco_all_sales"]
        lines += ["", "Every usable San Francisco sale (%d), Zillow ZIP value MAE %s, chosen model MAE %s, range "
                  "coverage %s." % (alls["zillow_zip_value"]["n"], zr._money(alls["zillow_zip_value"]["mae"]),
                                    zr._money(alls[chosen]["mae"]), zr._pct(alls["interval_coverage"])),
                  "", "### Why San Francisco is harder (diagnosis, no model change)", "",
                  "Log ratio = log(sale price / Zillow ZIP value). 0 means a sale at the ZIP value.", "",
                  "| Sale year | Sales | Actual median log ratio | Predicted median log ratio | Zillow ZIP value MAE "
                  "| Chosen model MAE |", "|---|---:|---:|---:|---:|---:|"]
        for year, s in report["san_francisco_by_sale_year"].items():
            lines.append("| %s | %d | %.3f | %.3f | %s | %s |" % (
                year, s["n"], s["median_log_ratio_actual"], s["median_log_ratio_predicted"],
                zr._money(s["zillow_mae"]), zr._money(s["chosen_mae"])))
        sp = report["log_ratio_spread_5_50_95"]
        lines += ["", "Spread of the log ratio (5th, 50th, 95th percentile): Seattle %s, San Francisco %s, the "
                  "model's San Francisco predictions %s." % (sp["seattle"], sp["san_francisco"],
                                                            sp["san_francisco_predicted"]),
                  "", "Two things the model cannot see: (1) San Francisco's detached houses sell well above the "
                  "ZIP value, and more so every year, while their size is typical for the ZIP. A likely reason is "
                  "that Zillow's single-family value includes attached row houses, while these sales are detached "
                  "houses only (pipeline/san_francisco.py keeps detached footprints). (2) The spread of actual "
                  "ratios is similar to Seattle's, but the six portable fields explain much less of it: the "
                  "predictions are far narrower than the actual ratios (no building grade, condition or view). "
                  "With the level also off in one direction, a range sized in King County is much too narrow. "
                  "Some local sales would be needed to correct the level and the range."]
    lines += ["", "## King County final test cities", "",
              "Same cities and rows as docs/zip_relative_evaluation.md (rows without a full King County record are "
              "left out so both models score the same houses).", "",
              "| Model | Cities | Rows | MAE |", "|---|---:|---:|---:|"]
    for key, s in report["all_final_test_cities"].items():
        lines.append("| %s | %d | %d | %s |" % (_label(key, chosen), s["cities"], s["n"], zr._money(s["mae"])))
    for name in report["final_test_cities"]:
        lines += _city(name, report["cities"][name], chosen)
    lines += ["", "## Tuning cities", "", "| Input set | Tuning MAE |", "|---|---:|"]
    for v, mae in report["tuning_mae_per_input_set"].items():
        lines.append("| %s | %s |" % (_label(v, chosen), zr._money(mae)))
    path.write_text("\n".join(lines).replace("$-", "-$") + "\n", encoding="utf-8")


# ------------------------------------------------------------------ main

def load_processed(processed: Path = PROCESSED_DIR, raw_dir: Path = RAW_DIR) -> Dict:
    from pipeline.san_francisco import FEATURE_COLUMNS as SF_FEATURES

    data = zr.load_processed(processed)
    types = {"zip": str, "property_id": str}
    need = ["san_francisco_sales.csv", "san_francisco_house_features.csv", "san_francisco_parcels.csv"]
    missing = [n for n in need if not (processed / n).exists()]
    if missing:
        raise FileNotFoundError("Missing %s. Run python -m pipeline.san_francisco --download first." % ", ".join(missing))
    data["kc_history"] = data.pop("zhvi_history")
    data["sf_sales"] = pd.read_csv(processed / "san_francisco_sales.csv", dtype=types)
    data["sf_features"] = pd.read_csv(processed / "san_francisco_house_features.csv",
                                      dtype={"property_id": str}).set_index("property_id")
    data["sf_parcels"] = pd.read_csv(processed / "san_francisco_parcels.csv", dtype=types)
    data["sf_local_cols"] = tuple(SF_FEATURES)
    data["raw_dir"] = raw_dir
    return data


def main() -> int:
    artifact, report = evaluate(load_processed())
    REAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tmp = REAL_MODEL_DIR / "portable_zip_relative.part"
    joblib.dump(artifact, tmp)
    tmp.replace(REAL_MODEL_DIR / "portable_zip_relative.joblib")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "portable_zip_relative_evaluation.json").write_text(json.dumps(report, indent=2) + "\n",
                                                                       encoding="utf-8")
    write_markdown(report)
    print("Chosen on tuning cities: %s" % report["chosen"])
    for k, v in report["tuning_mae_per_input_set"].items():
        print("  tuning %-48s %s" % (k, zr._money(v)))
    print("King County final test cities:")
    for k, s in report["all_final_test_cities"].items():
        print("  %-55s MAE %s (%d rows)" % (k, zr._money(s["mae"]), s["n"]))
    sf = report["san_francisco"]
    if "test_rows" in sf:
        print("San Francisco newest sales (%s rows):" % sf["splits"]["test"]["n"])
        for k, s in sf["test_rows"].items():
            print("  %-55s MAE %s  median %% error %s" % (k, zr._money(s["mae"]), s["median_percent_error"]))
        print("  range coverage %s" % sf["interval_coverage"])
    print("Report written to %s" % DOC_PATH)
    return 0


if __name__ == "__main__":
    # Run through the imported module so the saved model refers to pipeline.portable_zip_relative.
    from pipeline import portable_zip_relative as _module
    sys.exit(_module.main())
