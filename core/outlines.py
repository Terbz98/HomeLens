"""Building outlines around a house, for the small map in the side panel.

The outlines come live from each city's own public building layer, so nothing has to be downloaded first:

    Seattle        City of Seattle, Building Outlines 2023 (each outline carries its parcel number, PIN)
    San Francisco  DataSF building footprints (each footprint carries its parcel, mblr)
    Portland       Metro RLIS Building Footprint Database (building type, no parcel id we can match)

The confirmed house is the outline whose parcel matches it. When no parcel id is available (Portland, or a
house without one), it is the house-type outline that contains the house position, or else the nearest
one within MAX_HOUSE_DISTANCE_M. If none qualifies, no outline is highlighted and the panel shows a pin.

Only these three fixed hosts are ever contacted, with a short timeout. The answer contains outlines only.
"""
import math
from typing import Dict, List, Optional, Tuple

import httpx

RADIUS_M = 45.0
MAX_BUILDINGS = 60
MAX_HOUSE_DISTANCE_M = 25.0
TIMEOUT_S = 6.0

SOURCES = {
    "seattle": {
        "url": "https://services.arcgis.com/ZOyb2t4B0UYuYNYH/arcgis/rest/services/Building_Outlines_2023/FeatureServer/0/query",
        "credit": "Building outlines: City of Seattle (Building Outlines 2023).",
    },
    "portland": {
        "url": "https://services2.arcgis.com/McQ0OlIABe29rJJy/arcgis/rest/services/Building_Footprint_Database/FeatureServer/8/query",
        "credit": "Building outlines: Metro RLIS Building Footprint Database.",
    },
    "san_francisco": {
        "url": "https://data.sf.gov/resource/ynuv-fyni.geojson",
        "credit": "Building outlines: DataSF building footprints.",
    },
}


class OutlineError(Exception):
    pass


def _rings(geometry: Optional[Dict]) -> List[List[Tuple[float, float]]]:
    """Outer rings as (lat, lng) pairs. Holes are not drawn."""
    if not geometry:
        return []
    if geometry.get("type") == "Polygon":
        polygons = [geometry.get("coordinates") or []]
    elif geometry.get("type") == "MultiPolygon":
        polygons = geometry.get("coordinates") or []
    else:
        return []
    out = []
    for polygon in polygons:
        if polygon and len(polygon[0]) >= 3:
            out.append([(round(float(lat), 6), round(float(lng), 6)) for lng, lat in polygon[0]])
    return out


def _metres(lat: float, lng: float, lat0: float, lng0: float) -> Tuple[float, float]:
    return (lng - lng0) * 111320.0 * math.cos(math.radians(lat0)), (lat - lat0) * 110540.0


def contains(ring: List[Tuple[float, float]], lat: float, lng: float) -> bool:
    """Even-odd rule point-in-polygon test."""
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        (yi, xi), (yj, xj) = ring[i], ring[j]
        if (yi > lat) != (yj > lat) and lng < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def _centre_distance_m(ring: List[Tuple[float, float]], lat: float, lng: float) -> float:
    clat = sum(p[0] for p in ring) / len(ring)
    clng = sum(p[1] for p in ring) / len(ring)
    x, y = _metres(clat, clng, lat, lng)
    return math.hypot(x, y)


def _features(city_id: str, lat: float, lng: float, client: httpx.Client) -> List[Dict]:
    source = SOURCES[city_id]
    if city_id == "san_francisco":
        params = {"$select": "mblr,shape", "$limit": str(MAX_BUILDINGS),
                  "$where": "within_circle(shape,%.6f,%.6f,%d)" % (lat, lng, RADIUS_M)}
    else:
        params = {"geometry": "%.6f,%.6f" % (lng, lat), "geometryType": "esriGeometryPoint", "inSR": "4326",
                  "distance": str(RADIUS_M), "units": "esriSRUnit_Meter", "outSR": "4326", "f": "geojson",
                  "outFields": "PIN" if city_id == "seattle" else "BLDG_TYPE",
                  "resultRecordCount": str(MAX_BUILDINGS)}
    try:
        response = client.get(source["url"], params=params, timeout=TIMEOUT_S,
                              headers={"User-Agent": "HomeLens course project (local prototype)"})
    except httpx.HTTPError as exc:
        raise OutlineError("outline service unreachable: %s" % type(exc).__name__)
    if response.status_code != 200:
        raise OutlineError("outline service returned status %d" % response.status_code)
    try:
        return list(response.json().get("features") or [])[:MAX_BUILDINGS]
    except ValueError:
        raise OutlineError("outline service returned invalid JSON")


def _parcel_of(city_id: str, properties: Dict) -> Optional[str]:
    if city_id == "seattle":
        pin = str(properties.get("PIN") or "").strip()
        return pin.zfill(10) if pin.isdigit() else None
    if city_id == "san_francisco":
        mblr = str(properties.get("mblr") or "")
        if mblr.startswith("SF"):
            from pipeline.san_francisco import parcel_key
            return parcel_key(mblr[2:]) or None
    return None


def outlines(city_id: str, lat: float, lng: float, property_id: Optional[str],
             client: Optional[httpx.Client] = None) -> Dict:
    """Outlines near (lat, lng) with the confirmed house marked. Raises OutlineError when the service fails."""
    if city_id not in SOURCES:
        return {"status": "unavailable", "buildings": [], "credit": "",
                "message": "No building outlines are available for this city."}
    own = client or httpx.Client()
    try:
        features = _features(city_id, lat, lng, own)
    finally:
        if client is None:
            own.close()
    buildings = []
    for feature in features:
        properties = feature.get("properties") or {}
        is_house_type = city_id != "portland" or str(properties.get("BLDG_TYPE", "")).lower() == "house"
        parcel = _parcel_of(city_id, properties)
        for ring in _rings(feature.get("geometry")):
            buildings.append({"points": ring, "parcel": parcel, "house_type": is_house_type, "house": False})

    house = None
    if property_id:
        matches = [b for b in buildings if b["parcel"] == property_id]
        if matches:   # several outlines on one parcel: the largest is the house, the others garages or sheds
            house = max(matches, key=lambda b: _area(b["points"]))
    if house is None:
        candidates = [b for b in buildings if b["house_type"]]
        inside = [b for b in candidates if contains(b["points"], lat, lng)]
        if inside:
            house = inside[0]
        else:
            near = sorted(candidates, key=lambda b: _centre_distance_m(b["points"], lat, lng))
            if near and _centre_distance_m(near[0]["points"], lat, lng) <= MAX_HOUSE_DISTANCE_M:
                house = near[0]
    if house is not None:
        house["house"] = True
    return {
        "status": "ok" if buildings else "unavailable",
        "buildings": [{"points": [list(p) for p in b["points"]], "house": b["house"]} for b in buildings],
        "credit": SOURCES[city_id]["credit"],
        "message": "" if house is not None else "The house outline could not be identified; the pin marks its position.",
    }


def house_height_m(record: Optional[Dict]) -> Optional[float]:
    """Roughly how tall the house is, from its county record: the measured height where a city gives one
    (Portland, average roof height plus 1 m for the ridge), else 3 m per storey plus 1.5 m of roof."""
    if not record:
        return None
    height_ft = record.get("height_ft")
    if height_ft is not None and math.isfinite(height_ft) and height_ft > 0:
        metres = height_ft * 0.3048 + 1.0
    else:
        stories = record.get("stories")
        if stories is None or not math.isfinite(stories) or stories <= 0:
            return None
        metres = stories * 3.0 + 1.5
    return round(min(max(metres, 3.5), 20.0), 1)


def _area(ring: List[Tuple[float, float]]) -> float:
    lat0, lng0 = ring[0]
    pts = [_metres(lat, lng, lat0, lng0) for lat, lng in ring]
    return abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]))) / 2.0
