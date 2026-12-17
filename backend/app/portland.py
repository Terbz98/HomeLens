"""The HomeLens API with Portland per-house prices.

The standard server (uvicorn backend.app.main:app) is built with this module, so it is not started on its
own any more. Starting it directly still works:
    uvicorn backend.app.portland:create_portland_app --factory --host 127.0.0.1 --port 8000

Everything except Portland is answered by the standard code, unchanged. A Portland house that is matched to
its county record gets its own price from models/real/portland.joblib (pipeline/train_portland.py). Any other
Portland address gets the area-level estimate, exactly as before.
"""
import logging
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from backend.app.cities import Locator, zip_from_address
from backend.app.config import Settings, load_settings
from backend.app.estimator import NO_RANGE_FEW_ROWS, NO_RANGE_SCENARIO, Estimator, _round_to
from backend.app.main import create_app
from core import furniture
from core import portland as pdx
from core.features import RENT_PRICE_LIMITS, SALE_PRICE_LIMITS, is_valid_price
from core.geo import haversine_m, load_cities
from core.imagery import get_provider
from core.paths import ROOT
from core.task5_rent import scale_rent

log = logging.getLogger("homelens")

MODEL_FILE = "portland.joblib"
# The request must be at the matched parcel's own position, so a stale parcel id cannot price another house.
MAX_POSITION_GAP_M = 10.0
# A full street address is unique in Portland, so the map pin may be this far from the middle of the lot.
MAX_ADDRESS_GAP_M = 250.0
NO_RECORD_NOTE = "A house-specific range requires an address that matches a county house record."


class PortlandLocator(Locator):
    """Adds exact street-address matching for Portland parcels."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._portland = {}
        if self._parcels is not None:
            rows = self._parcels[self._parcels["property_id"].astype(str).str.startswith(pdx.ID_PREFIX)].copy()
            rows["street_key"] = rows["address"].map(pdx.street_key)
            rows = rows[rows["street_key"].ne("")].drop_duplicates("street_key", keep=False)
            self._portland = rows.set_index("street_key").to_dict("index")

    def parcel_for_address(self, lat: float, lon: float, address: Optional[str]) -> Optional[Dict]:
        found = self._portland.get(pdx.street_key(address))
        if found is not None and "PORTLAND" in address.upper():
            distance = float(haversine_m(lat, lon, found["lat"], found["lon"]))
            zip_code = zip_from_address(address.split(",", 1)[1]) if "," in address else None
            if distance <= MAX_ADDRESS_GAP_M and zip_code in (None, found["zip"]):
                return {**found, "distance_m": round(distance, 1)}
        parcel = super().parcel_for_address(lat, lon, address)
        # Same house number on the next street is not a match in Portland: the whole street name must agree.
        if parcel and parcel["property_id"].startswith(pdx.ID_PREFIX):
            return None
        return parcel


class PortlandEstimator(Estimator):
    """Answers Portland houses from the Portland model and passes every other city to the standard estimator."""

    def __init__(self, *args, portland: Optional[Dict] = None, **kwargs):
        super().__init__(*args, **kwargs)
        if portland is not None and portland.get("synthetic_training_data") is not False:
            raise ValueError("the Portland model must be trained on real sales")
        self.portland = portland if self.bundle and not self.demo else None
        self._positions = (self.portland["parcels"].set_index("property_id")[["lat", "lon"]]
                           if self.portland else None)
        # The unmodified estimator has no Portland sale model, so it always gives the area-level answer.
        self._standard = Estimator(self.bundle, self.provider, self.package, self.demo, embed_fn=self._embed)

    def has_per_house_model(self, city: Dict) -> bool:
        if city["id"] == pdx.CITY:
            return self.portland is not None
        return super().has_per_house_model(city)

    def _photo_model(self, city: Dict) -> Optional[Dict]:
        return None if city["id"] == pdx.CITY else super()._photo_model(city)

    def house_record(self, property_id: Optional[str], city: Optional[Dict] = None) -> Optional[Dict]:
        if city and city["id"] == pdx.CITY:
            return pdx.lookup(self.portland["features"], property_id) if self.portland else None
        return super().house_record(property_id, city)

    def _at_parcel(self, property_id: str, lat: float, lon: float) -> bool:
        if property_id not in self._positions.index:
            return False
        position = self._positions.loc[property_id]
        return float(haversine_m(lat, lon, position["lat"], position["lon"])) <= MAX_POSITION_GAP_M

    def estimate(self, lat: float, lon: float, city: Dict, metro_id: Optional[str], use_image: bool = True,
                 property_id: Optional[str] = None) -> Dict:
        if city["id"] != pdx.CITY or self.portland is None:
            return super().estimate(lat, lon, city, metro_id, use_image=use_image, property_id=property_id)
        result = self._standard.estimate(lat, lon, city, metro_id, use_image=use_image)
        record = self.house_record(property_id, city)
        if record is None or not self._at_parcel(property_id, lat, lon):
            result["estimates"][0]["interval_note"] = NO_RECORD_NOTE
            return result
        sale = self.portland["house"]
        row = [lat, lon, sale["time_index"]] + [record[c] for c in sale["feature_cols"]]
        price = float(sale["model"].predict(np.array([row], dtype=float))[0])
        if not is_valid_price(price, *SALE_PRICE_LIMITS):
            return result
        return self._per_house(result, _round_to(price, 1000), record, lat, lon, metro_id)

    @staticmethod
    def _range_for(buy: int, spec: Optional[Dict]) -> Optional[Dict]:
        """The width of this house's predicted-price group, when the model has one per group."""
        if not spec or not spec.get("price_groups"):
            return spec
        group = next(g for g in spec["price_groups"] if g["up_to_usd"] is None or buy <= g["up_to_usd"])
        return dict(spec, relative_half_width=group["relative_half_width"])

    @staticmethod
    def _typical_miss(sale: Dict) -> Optional[float]:
        miss = sale.get("test_median_percent_error")
        return round(100 * miss, 2) if miss is not None else None

    def _per_house(self, result: Dict, buy: int, record: Dict, lat: float, lon: float, metro_id: Optional[str]) -> Dict:
        """Replace the four area-level cards with this house's own numbers."""
        sale = self.portland["house"]
        interval = self._interval(buy, self._range_for(buy, sale["interval"]))
        note = ("About %.0f%% of test houses sold inside a range this wide."
                % (100 * sale["interval"]["measured_coverage_on_test"]) if interval else NO_RANGE_FEW_ROWS)
        facts = "Predicted for this house from real Portland sale records. Inputs: its location and its house record (%s)."
        pack = furniture.summary(self.package)
        standard = {card["key"]: card for card in result["estimates"]}
        cards = dict(standard)
        cards["buy_unfurnished"] = self._card("buy_unfurnished", buy, "USD", "trained", "per_house_model",
                                              facts % pdx.describe(record), interval, note,
                                              self._typical_miss(sale))
        cards["buy_furnished"] = self._card(
            "buy_furnished", int(round(furniture.furnished_purchase(buy, self.package))), "USD", "scenario",
            "assumption_added", standard["buy_furnished"]["explanation"], None, NO_RANGE_SCENARIO)
        limitations = result["limitations"][:2] + [
            "Facts about the house come from Multnomah County, Metro and RealEstateDataset records, not from an "
            "inspection. They can be out of date, and interior condition is not known."]

        rent, yield_percent = self._house_rent(buy, lat, lon, metro_id)
        if rent is not None:
            cards["rent_unfurnished"] = self._card(
                "rent_unfurnished", rent, "USD/month", "scenario", "derived_house_estimate",
                "House-price-based monthly rent: predicted purchase price times the local single-family-adjusted "
                "monthly rent-to-price ratio. This is a derived estimate, not a model trained on individual rental "
                "contracts. Local annual gross yield: %.2f%%." % yield_percent,
                None, "No validated rent range: individual rental labels are unavailable.")
            cards["rent_furnished"] = self._card(
                "rent_furnished", int(round(furniture.furnished_rent(rent, self.package))), "USD/month", "scenario",
                "assumption_added",
                "The rent without furniture plus $%s per month, a scenario amount: the package cost spread over %d "
                "months. It is not a measured furnished-rent premium."
                % (format(int(round(pack["monthly_amount_usd"])), ","), pack["rent_spread_months"]),
                None, NO_RANGE_SCENARIO)
            limitations.append("House-specific rent assumes the same rent-to-price ratio as the area; individual rents "
                               "have not been validated.")
        else:
            limitations.append("Rent is an area-level figure; a usable house-specific adjustment was not available.")
        result["estimates"] = [cards[card["key"]] for card in result["estimates"]]
        result["limitations"] = limitations
        result["prediction_mode"] = "location_plus_house_record"
        result["any_ok"] = True
        result["data_period"]["sale"] = "Portland sales from %s to %s" % (self.portland["sales_from"],
                                                                          self.portland["sales_to"])
        result["attributions"] = result["attributions"] + [
            "Sale records and house facts: %s." % self.portland["price_source"],
            "Parcel positions and building footprints: Metro RLIS.",
            "Bedrooms and bathrooms: RealEstateDataset."]
        return result

    def _house_rent(self, buy: int, lat: float, lon: float, metro_id: Optional[str]):
        """Same rule as the standard estimator: house price times the area's rent-to-price ratio."""
        area_rent, area_sale = self.bundle.get("area_rent"), self.bundle.get("area_sale")
        if area_rent is None or area_sale is None:
            return None, None
        point = np.array([[lat, lon]])
        raw = float(area_rent.predict(point)[0])
        ratio = (self.manifest.get("metro_rent_ratio") or {}).get(metro_id or "")
        raw *= ratio["ratio"] if ratio else 1.0
        local_sale = float(area_sale.predict(point)[0])
        if not (is_valid_price(raw, *RENT_PRICE_LIMITS) and is_valid_price(local_sale, *SALE_PRICE_LIMITS)):
            return None, None
        rent = scale_rent(buy, local_sale, raw)
        if rent is None or not is_valid_price(rent, *RENT_PRICE_LIMITS):
            return None, None
        return _round_to(rent, 10), 1200 * raw / local_sale


def create_portland_app(settings: Optional[Settings] = None, geocoder=None):
    """The standard app, built with the Portland estimator and locator."""
    if settings is None:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        load_dotenv(ROOT / ".env")
        settings = load_settings()
    estimator = PortlandEstimator.from_dir(settings.model_dir, get_provider(settings.mapillary_token),
                                           furniture.load_package(), settings.demo,
                                           house_features_path=settings.house_features_path,
                                           photo_mode=settings.photo_model,
                                           san_francisco_preview=settings.san_francisco_preview)
    path = settings.model_dir / MODEL_FILE
    if path.is_file() and not settings.demo:
        estimator = PortlandEstimator(estimator.bundle, estimator.provider, estimator.package, estimator.demo,
                                      house_table=estimator.house_table, photo_mode=estimator.photo_mode,
                                      san_francisco=estimator.san_francisco, king_county=estimator.king_county,
                                      portland=joblib.load(path))
    else:
        log.warning("No Portland model found. Run python -m pipeline.train_portland. Portland stays area-level.")
    extra = [m["parcels"] for m in (estimator.san_francisco, estimator.king_county, estimator.portland) if m]
    locator = PortlandLocator.from_files(settings.zip_table_path, load_cities() + estimator.extra_cities,
                                         settings.parcels_path, pd.concat(extra, ignore_index=True) if extra else None,
                                         estimator.king_county["zip_cities"] if estimator.king_county else None)
    return create_app(settings=settings, estimator=estimator, locator=locator, geocoder=geocoder)
