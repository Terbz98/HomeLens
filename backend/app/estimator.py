"""Turn a confirmed house location into the four HomeLens estimates."""
import logging
import math
from datetime import date
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np

from core import furniture, house_features
from core import zip_relative as zrel
from core.features import RENT_PRICE_LIMITS, SALE_PRICE_LIMITS, is_valid_price
from core.imagery import ExteriorImage, ImageryError, ImageryProvider
from core.task5_rent import scale_rent

log = logging.getLogger("homelens")

LABELS = {
    "buy_unfurnished": "Buy, without furniture",
    "buy_furnished": "Buy, with furniture",
    "rent_unfurnished": "Rent, without furniture",
    "rent_furnished": "Rent, with furniture",
}

NO_RANGE_AREA = ("A reliable range is unavailable. This is an area-level figure and there are no "
                 "per-house prices for this city to check a range against.")
NO_RANGE_SCENARIO = "No range is shown because the furniture amount is an assumption, not a prediction."
NO_RANGE_FEW_ROWS = "A reliable range is unavailable because there were too few rows to calibrate one."


def previous_sale_text(record: Optional[Dict]) -> str:
    """'its previous sale, about 6 years earlier, moved forward by local price changes', or ''."""
    if not record:
        return ""
    years = record.get("years_since_prev_sale")
    if years is None or not math.isfinite(years) or not math.isfinite(record.get("prev_sale_adj_log", float("nan"))):
        return ""
    return ("its previous sale, about %d year%s earlier, moved forward by local price changes"
            % (max(1, round(years)), "" if round(years) <= 1 else "s"))


def _round_to(value: float, step: int) -> int:
    return int(round(value / step) * step)


def _default_embed(jpeg_bytes: bytes, encoder: str = "resnet18") -> np.ndarray:
    from core.embed import embed_image  # imported late: torch is slow to load
    return embed_image(jpeg_bytes, encoder)


class Estimator:
    """Holds the trained models and produces estimates.

    `bundle` is the dictionary saved by pipeline.train, or None when no
    models have been trained yet.
    """

    def __init__(self, bundle: Optional[Dict], provider: ImageryProvider, package: Dict, demo: bool,
                 embed_fn: Callable[..., np.ndarray] = _default_embed, house_table=None, photo_mode: str = "on",
                 san_francisco: Optional[Dict] = None, king_county: Optional[Dict] = None):
        self.bundle = bundle
        self.house_table = house_table
        self.san_francisco = san_francisco if bundle and not demo else None
        if king_county is not None and king_county.get("synthetic_training_data") is not False:
            raise ValueError("the King County cities model must be trained on real sales")
        self.king_county = king_county if bundle and not demo else None
        self.photo_mode = photo_mode
        self.provider = provider
        self.package = package
        self.demo = demo
        self._embed = embed_fn
        if bundle is not None and bool(bundle["manifest"]["synthetic_training_data"]) != bool(demo):
            # Never serve synthetic-data models as real, or real models as demo.
            raise ValueError("model bundle kind does not match the server mode")

    @classmethod
    def from_dir(cls, model_dir: Path, provider: ImageryProvider, package: Dict, demo: bool,
                 house_features_path: Optional[Path] = None, photo_mode: str = "on",
                 san_francisco_preview: bool = False) -> "Estimator":
        path = Path(model_dir) / "bundle.joblib"
        bundle = joblib.load(path) if path.exists() else None
        table = house_features.load_table(house_features_path) if house_features_path else None
        candidate = Path(model_dir) / "san_francisco.joblib"
        sf = joblib.load(candidate) if bundle and san_francisco_preview and not demo and candidate.is_file() else None
        kc = None
        for name in (zrel.LOCAL_ARTIFACT_FILE, zrel.ARTIFACT_FILE):   # the local King County model first
            kc_path = Path(model_dir) / name
            if bundle and not demo and kc_path.is_file():
                kc = joblib.load(kc_path)
                break
        return cls(bundle, provider, package, demo, house_table=table, photo_mode=photo_mode, san_francisco=sf,
                   king_county=kc)

    # ------------------------------------------------------------ status helpers

    @property
    def loaded(self) -> bool:
        return self.bundle is not None

    @property
    def manifest(self) -> Optional[Dict]:
        return self.bundle["manifest"] if self.bundle else None

    @property
    def model_version(self) -> Optional[str]:
        return self.manifest["model_version"] if self.bundle else None

    @property
    def extra_cities(self) -> List[Dict]:
        """Cities served by the ZIP-relative model, in addition to config/cities.json."""
        return list(self.king_county["cities"]) if self.king_county else []

    def city_of_property(self, property_id: Optional[str]) -> Optional[Dict]:
        """The ZIP-relative city a county parcel is in, whatever city its ZIP code is filed under."""
        if not (self.king_county and property_id) or property_id not in self.king_county["houses"].index:
            return None
        city_id = str(self.king_county["houses"].loc[property_id, "city_id"])
        return next((c for c in self.king_county["cities"] if c["id"] == city_id), None)

    def has_per_house_model(self, city: Dict) -> bool:
        if zrel.is_zip_relative_city(city):
            return self.king_county is not None
        if city["id"] == "san_francisco":
            return bool(self.san_francisco and self.san_francisco.get("house"))
        return bool(self.bundle and city.get("per_house_sales") and self.bundle.get("seattle_sale"))

    def _photo_model(self, city: Dict) -> Optional[Dict]:
        if zrel.is_zip_relative_city(city):
            return None
        if city["id"] == "san_francisco":
            return self.san_francisco.get("photo") if self.san_francisco else None
        return self.bundle.get("seattle_photo") if self.bundle else None

    def _photo_allowed(self, photo: Optional[Dict]) -> bool:
        if not photo or self.photo_mode == "off":
            return False
        return self.photo_mode == "on" or bool(photo.get("serve"))

    def photo_model_served(self, city: Dict) -> bool:
        return bool(self.has_per_house_model(city) and self._photo_allowed(self._photo_model(city)))

    def house_record(self, property_id: Optional[str], city: Optional[Dict] = None) -> Optional[Dict]:
        """The county facts for this parcel, when a house-record model exists and the parcel is known."""
        if zrel.is_zip_relative_city(city):
            found = zrel.house(self.king_county, property_id) if self.king_county else None
            return found["record"] if found else None
        if city and city["id"] == "san_francisco":
            if not self.has_per_house_model(city):
                return None
            return house_features.lookup(self.san_francisco["features"], property_id,
                                         self.san_francisco["house"]["feature_cols"])
        if not (self.bundle and self.bundle.get("seattle_house")):
            return None
        return house_features.lookup(self.house_table, property_id)

    def _photo_effect_text(self, city: Dict) -> str:
        """One sentence on what photos did in testing, from the training report."""
        if city["id"] == "san_francisco":
            report = self.san_francisco["photo_report"]
        else:
            report = (self.manifest or {}).get("metrics", {}).get("seattle_photo", {})
        c = report.get("test_comparison")
        if not c:
            return ""
        change = c["mae_lowered_by_usd"]
        return (" In testing, adding the photo %s the average error by $%s (%s)."
                % ("lowered" if change >= 0 else "raised", format(int(round(abs(change))), ","), c["verdict"]))

    # ------------------------------------------------------------ the photo step

    def _photo_adjustment(self, lat: float, lon: float, city: Dict, use_image: bool,
                          base_name: str = "location_only") -> Tuple[Dict, Optional[float]]:
        """Try to get a photo-based adjustment factor for the location-only price.

        Returns (image info for the response, factor or None).
        """
        if not use_image:
            return {"status": "not_requested", "message": "You asked for a location-only estimate."}, None
        photo = self._photo_model(city) if self.has_per_house_model(city) else None
        if photo is None:
            return {"status": "no_photo_model",
                    "message": "No photo model has been trained for this city, so the visible exterior was not analyzed."}, None
        if not self._photo_allowed(photo):
            return {"status": "no_photo_model",
                    "message": "The photo model did not beat the model without photos in testing, so it is not used."}, None
        if photo.get("base", "location_only") != base_name:
            # The photo model corrects one particular sale model. It is not valid on top of another one.
            return {"status": "no_photo_model",
                    "message": "No county record was found for this house, so the photo model, which corrects the "
                               "house-record model, was not used."}, None
        if not self.provider.configured:
            return {"status": "not_configured",
                    "message": "No licensed imagery source is set up on the server, so the visible exterior was not analyzed."}, None
        fallback = ("The house record was used." if city["id"] == "san_francisco" else "Location only was used.")
        try:
            image = self.provider.find_best(lat, lon)
        except ImageryError as exc:
            log.warning("imagery search failed: %s", exc)
            return {"status": "error", "message": "The imagery source could not be reached. " + fallback}, None
        if image is None:
            return {"status": "unavailable",
                    "message": "No licensed street photo was found close enough to this house."}, None
        try:
            embedding = self._embed(self.provider.download(image), photo.get("encoder", "resnet18"))
            factor = float(math.exp(float(photo["residual_model"].predict(np.asarray(embedding).reshape(1, -1))[0])))
        except Exception as exc:  # any failure here falls back to location only
            log.warning("photo step failed: %s", type(exc).__name__)
            return {"status": "error", "message": "The photo could not be analyzed. " + fallback}, None
        if not (math.isfinite(factor) and 0.2 <= factor <= 5.0):
            return {"status": "error", "message": "The photo model gave an unusable result. " + fallback}, None
        return self._image_info(image, "used", "This licensed street photo was analyzed for the estimate."
                                + self._photo_effect_text(city)), factor

    @staticmethod
    def _image_info(image: ExteriorImage, status: str, message: str) -> Dict:
        return {
            "status": status, "message": message, "provider": image.provider, "image_id": image.image_id,
            "thumb_url": image.thumb_url, "page_url": image.page_url, "creator": image.creator,
            "captured_at": image.captured_at, "license": image.license, "distance_m": image.distance_m,
        }

    # ------------------------------------------------------------ the estimate

    def _interval(self, amount: int, spec: Optional[Dict]) -> Optional[Dict]:
        if not spec:
            return None
        half = spec["relative_half_width"]
        return {
            "low_usd": _round_to(amount * (1 - half), 1000),
            "high_usd": _round_to(amount * (1 + half), 1000),
            "target_coverage": spec["target_coverage"],
            "measured_coverage": spec["measured_coverage_on_test"],
            "method": spec["method"],
        }

    def _card(self, key: str, amount: Optional[float], unit: str, kind: str, basis: str,
              explanation: str, interval: Optional[Dict] = None, interval_note: str = "",
              typical_miss: Optional[float] = None) -> Dict:
        limits = SALE_PRICE_LIMITS if unit == "USD" else RENT_PRICE_LIMITS
        ok = amount is not None and is_valid_price(amount, *limits)
        return {
            "key": key,
            "label": LABELS[key],
            "status": "ok" if ok else "unavailable",
            "amount_usd": int(amount) if ok else None,
            "unit": unit,
            "kind": "demo" if self.demo else kind,
            "basis": basis,
            "interval": interval if ok else None,
            "interval_note": interval_note if ok else "No estimate could be made.",
            "explanation": explanation if ok else "The model did not produce a usable number for this location.",
            "typical_miss_percent": typical_miss if ok else None,
        }

    def _zip_relative_buy(self, city: Dict, found: Dict) -> Tuple[Optional[int], str, Optional[Dict], str]:
        """Buy price, explanation, range and range note from the ZIP-relative or the King County model."""
        price = found["price"]
        buy = _round_to(price, 1000) if is_valid_price(price, *SALE_PRICE_LIMITS) else None
        if found.get("kind") == "local":
            inputs = "its location and its county record (%s)" % house_features.describe(found["record"])
            prev = previous_sale_text(found["record"])
            text = ("Predicted for this house by a model trained on real King County sales, including %s's own. "
                    "Inputs: %s%s. In testing on recent %s sales the typical miss was %.1f%% (average $%s), "
                    "against $%s for the Zillow ZIP value alone."
                    % (city["name"], inputs, " and " + prev if prev else "", city["name"],
                       city["test_median_percent_error"], format(int(round(city["test_mae_usd"])), ","),
                       format(int(round(city["zillow_mae_usd"])), ",")))
            spec = (dict(self.king_county["interval"], measured_coverage_on_test=city["measured_coverage_on_test"])
                    if self.king_county.get("interval") and city.get("measured_coverage_on_test") is not None else None)
            if spec and city.get("range_half_width"):
                spec["relative_half_width"] = city["range_half_width"]   # sized on this city's own sales
            interval = self._interval(buy, spec) if buy and spec else None
            note = ("About %.0f%% of recent %s sales sold inside a range this wide (target 80%%)."
                    % (100 * city["measured_coverage_on_test"], city["name"]) if interval else NO_RANGE_FEW_ROWS)
            return buy, text, interval, note
        share = math.exp(found["log_ratio"]) - 1
        text = ("Predicted for this house by a model trained on Seattle sales, because %s has no model of its own. "
                "From its county record (%s) and how it compares with the typical house in ZIP %s and its %d nearest "
                "houses, the model puts it %s%% %s the Zillow value of the ZIP ($%s, %s). In testing on recent %s "
                "sales the average error was $%s, against $%s for the Zillow ZIP value alone."
                % (city["name"], house_features.describe(found["record"]), found["zip"],
                   self.king_county["neighbors_k"], format(abs(100 * share), ".0f"), "above" if share >= 0 else "below",
                   format(int(round(found["zip_value"])), ","), found["zip_month"], city["name"],
                   format(int(round(city["test_mae_usd"])), ","), format(int(round(city["zillow_mae_usd"])), ",")))
        spec = dict(self.king_county["interval"], measured_coverage_on_test=city["measured_coverage_on_test"])
        interval = self._interval(buy, spec) if buy else None
        if city["role"] == "tuning":
            note = ("About %.0f%% of recent %s sales sold inside a range this wide. The range was sized on recent sales "
                    "in %s, so this is not a fully independent check; in the cities kept for the final test it held "
                    "%.0f%%." % (100 * city["measured_coverage_on_test"], city["name"],
                                 " and ".join(", ".join(self.king_county["tuning_cities"]).rsplit(", ", 1)), 100 * self.king_county["final_test_coverage"]))
        else:
            note = ("About %.0f%% of recent %s sales sold inside a range this wide, in a test kept apart from every "
                    "model choice." % (100 * city["measured_coverage_on_test"], city["name"]))
        return buy, text, interval, note

    def estimate(self, lat: float, lon: float, city: Dict, metro_id: Optional[str], use_image: bool = True,
                 property_id: Optional[str] = None) -> Dict:
        """Build the estimate block for a house in a supported city."""
        if not self.loaded:
            raise RuntimeError("no models are loaded")
        manifest = self.manifest
        period = manifest["data_period"]
        attributions = ["Home value and rent indexes: Zillow Research (ZHVI and ZORI).",
                        "ZIP center points: US Census Bureau Gazetteer."]
        limitations = [
            "These are estimates of current market prices. They are not appraisals, forecasts or guarantees.",
            "A photo of the outside cannot show furniture. The furnished numbers add one fixed, assumed furniture package.",
        ]

        # ---- buy price
        is_sf = city["id"] == "san_francisco"
        has_house_model = self.has_per_house_model(city)
        record = self.house_record(property_id, city) if has_house_model else None
        mode = "location_only"
        sale_period = "Zillow home values for %s" % period["area_sale_month"]
        zip_relative = (zrel.predict(self.king_county, property_id)
                        if zrel.is_zip_relative_city(city) and record is not None else None)
        if zip_relative is not None:
            buy, buy_text, buy_interval, buy_note = self._zip_relative_buy(city, zip_relative)
            buy_miss = city.get("test_median_percent_error") if zip_relative.get("kind") == "local" else None
            buy_basis = "per_house_model"
            mode = "location_plus_house_record"
            image_info = ({"status": "no_photo_model", "message": "Photos are not used by the model for this city, "
                                                                  "so the visible exterior was not analyzed."}
                          if use_image else {"status": "not_requested",
                                             "message": "You asked for a location-only estimate."})
            if zip_relative.get("kind") == "local":
                sale_period = "King County sales from %s to %s" % (self.king_county["sales_from"],
                                                                    self.king_county["sales_to"])
                limitations.append("Facts about the house come from the King County record for this parcel, not "
                                   "from an inspection. The record can be out of date.")
            else:
                sale_period = "Model trained on Seattle sales; Zillow ZIP value for %s" % zip_relative["zip_month"]
                limitations.append("This city has no model trained on its own sales. The price comes from a model "
                                   "trained on Seattle sales, applied to this city's Zillow ZIP value. Facts about "
                                   "the house come from the King County record for this parcel, not from an "
                                   "inspection.")
            attributions.append("House record: King County Department of Assessments.")
        elif has_house_model and (record is not None or not is_sf) and not zrel.is_zip_relative_city(city):
            if record is not None:
                sale = self.san_francisco["house"] if is_sf else self.bundle["seattle_house"]
                row = [lat, lon, sale["time_index"]] + [record[c] for c in sale["feature_cols"]]
                base_name = "location_plus_house_record"
                mode = "location_plus_house_record"
                if is_sf:
                    limitations.append("The assessor's house details may be out of date.")
                else:
                    limitations.append("Facts about the house (living area, rooms, grade, condition) come from the "
                                       "King County record for this parcel, not from an inspection. The record can be "
                                       "out of date.")
            else:
                sale = self.bundle["seattle_sale"]
                row = [lat, lon, sale["time_index"]]
                base_name = "location_only"
                limitations.append("No county record was matched to this house, so nothing about the building "
                                   "itself is used: no floor area, rooms or condition.")
            base = float(sale["model"].predict(np.array([row]))[0])
            image_info, factor = self._photo_adjustment(lat, lon, city, use_image, base_name)
            spec = sale["interval"]
            if factor is not None:
                base *= factor
                mode = "location_plus_house_record_plus_image" if record is not None else "location_plus_image"
                spec = self._photo_model(city)["interval"]
            buy = _round_to(base, 1000) if is_valid_price(base, *SALE_PRICE_LIMITS) else None
            buy_basis = "per_house_model"
            # Half of the test sales were within this share of the model's price (measured without a photo).
            miss = sale.get("test_median_percent_error")
            if miss is None and not is_sf:
                miss = (manifest.get("metrics", {}).get("seattle_house" if record is not None else "seattle_sale") or {}).get("test_median_percent_error")
            buy_miss = round(100 * miss, 2) if miss is not None else None
            inputs = ["its location"]
            if record is not None:
                facts = house_features.describe_san_francisco(record) if is_sf else house_features.describe(record)
                inputs.append("its county record (%s)" % facts)
                prev = previous_sale_text(record)
                if prev:
                    inputs.append(prev)
            if factor is not None:
                inputs.append("a licensed street photo")
            buy_text = ("Predicted for this house from real %s sale records. Inputs: %s."
                        % (city["name"], ", ".join(inputs[:-1]) + " and " + inputs[-1] if len(inputs) > 1 else inputs[0]))
            buy_interval = self._interval(buy, spec) if buy else None
            buy_note = ("About %.0f%% of test houses sold inside a range this wide." % (100 * spec["measured_coverage_on_test"])
                        if buy_interval else NO_RANGE_FEW_ROWS)
            if is_sf:
                sale_period = "%s training sales from %s to %s" % (
                    city["name"], self.san_francisco["sales_from"], self.san_francisco["sales_to"])
                attributions.extend(("House record: San Francisco Assessor-Recorder via DataSF.",
                                     "Sale records: %s." % self.san_francisco["price_source"]))
            else:
                sale_period = "%s sales from %s to %s" % (
                    city["name"], period["seattle_sales_from"], period["seattle_sales_to"])
                attributions.append("Sale records: King County Department of Assessments.")
        else:
            area_sale = self.bundle.get("area_sale")
            base = float(area_sale.predict(np.array([[lat, lon]]))[0]) if area_sale is not None else float("nan")
            buy = _round_to(base, 1000) if is_valid_price(base, *SALE_PRICE_LIMITS) else None
            buy_basis = "area_level_model"
            buy_miss = None
            buy_text = ("Typical single-family home value near this spot, from Zillow ZIP level values. "
                        "It is not specific to this house.")
            buy_interval = None
            buy_note = NO_RANGE_AREA
            if has_house_model:
                buy_note = "A house-specific range requires a complete assessor record."
                if zrel.is_zip_relative_city(city):
                    buy_note = ("A house-specific estimate requires an address that matches a single-family house "
                                "with a complete King County record.")
            if use_image:
                image_info = {"status": "no_photo_model",
                              "message": ("A complete house record is required to use a photo for this estimate."
                                          if has_house_model else "No photo model is available for this city, "
                                          "so the visible exterior was not analyzed.")}
            else:
                image_info = {"status": "not_requested", "message": "You asked for a location-only estimate."}
            limitations.append("For this city the buy price is an area-level figure, not a value for this specific house. "
                               "Nothing about the building itself is used.")

        # ---- rent
        area_rent = self.bundle.get("area_rent")
        ratio_info = (manifest.get("metro_rent_ratio") or {}).get(metro_id or "")
        rent = None
        rent_kind = "trained"
        rent_basis = "area_level_model"
        rent_note = NO_RANGE_AREA
        rent_text = "No rent model is available."
        if area_rent is not None:
            raw = float(area_rent.predict(np.array([[lat, lon]]))[0])
            if ratio_info:
                raw *= ratio_info["ratio"]
                rent_text = ("Area-level figure: the Zillow ZIP rent index near this spot (all home types), multiplied by "
                             "%.2f, the single-family to all-homes rent ratio for the %s metro area."
                             % (ratio_info["ratio"], ratio_info["metro"]))
            else:
                rent_text = "Area-level figure: the Zillow ZIP rent index near this spot (all home types)."
            rent = _round_to(raw, 10) if is_valid_price(raw, *RENT_PRICE_LIMITS) else None
        # A derived scenario, not an individually trained rental model.
        area_sale = self.bundle.get("area_sale")
        if rent is not None and buy is not None and area_sale is not None and mode != "location_only" and buy_basis == "per_house_model":
            local_sale = float(area_sale.predict(np.array([[lat, lon]]))[0])
            derived = scale_rent(buy, local_sale, raw) if is_valid_price(local_sale, *SALE_PRICE_LIMITS) else None
            if derived is not None and is_valid_price(derived, *RENT_PRICE_LIMITS):
                rent = _round_to(derived, 10)
                rent_kind = "scenario"
                rent_basis = "derived_house_estimate"
                rent_note = "No validated rent range: individual rental labels are unavailable."
                rent_text = ("House-price-based monthly rent: predicted purchase price times the local "
                             "single-family-adjusted monthly rent-to-price ratio. This is a derived estimate, "
                             "not a model trained on individual rental contracts. "
                             "Local annual gross yield: %.2f%%." % (1200 * raw / local_sale))
        if rent_basis == "derived_house_estimate":
            limitations.append("House-specific rent assumes the same rent-to-price ratio as the area; individual rents have not been validated.")
        else:
            limitations.append("Rent is an area-level figure; a usable house-specific adjustment was not available.")

        # ---- furnished scenario
        pack = furniture.summary(self.package)
        buy_f = int(round(furniture.furnished_purchase(buy, self.package))) if buy else None
        rent_f = int(round(furniture.furnished_rent(rent, self.package))) if rent else None

        cards = [
            self._card("buy_unfurnished", buy, "USD", "trained", buy_basis, buy_text, buy_interval, buy_note,
                       buy_miss),
            self._card("buy_furnished", buy_f, "USD", "scenario", "assumption_added",
                       "The price without furniture plus $%s, the assumed resale value of the standard furniture package."
                       % format(int(round(pack["resale_value_usd"])), ","), None, NO_RANGE_SCENARIO),
            self._card("rent_unfurnished", rent, "USD/month", rent_kind, rent_basis, rent_text, None, rent_note),
            self._card("rent_furnished", rent_f, "USD/month", "scenario", "assumption_added",
                       "The rent without furniture plus $%s per month, a scenario amount: the package cost spread over %d months. "
                       "It is not a measured furnished-rent premium."
                       % (format(int(round(pack["monthly_amount_usd"])), ","), pack["rent_spread_months"]), None, NO_RANGE_SCENARIO),
        ]
        if image_info["status"] == "used":
            attributions.append("Photo: Mapillary contributor %s, %s." % (image_info.get("creator") or "unknown", image_info["license"]))
        if self.demo:
            limitations.insert(0, "DEMO MODE: these numbers come from models trained on synthetic data. They are not real valuations.")
            attributions = ["Demo mode: synthetic fixture data generated by this project."]

        any_ok = any(c["status"] == "ok" for c in cards)
        return {
            "prediction_mode": mode if any_ok else "none",
            "estimates": cards,
            "image": image_info,
            "furniture": pack,
            "data_period": {"sale": sale_period, "rent": "Zillow rent index for %s" % period["area_rent_month"]},
            "limitations": limitations,
            "attributions": attributions,
            "any_ok": any_ok,
            "estimate_date": date.today().isoformat(),
        }
