"""Building outlines for the small map: the house is found by parcel, by position, or not at all."""
import httpx
import pytest

from core import outlines

SQUARE = [[-122.35610, 47.65605], [-122.35590, 47.65605], [-122.35590, 47.65620], [-122.35610, 47.65620],
          [-122.35610, 47.65605]]
FAR = [[-122.35700, 47.65700], [-122.35690, 47.65700], [-122.35690, 47.65710], [-122.35700, 47.65700]]


def fake(features, seen=None):
    def handler(request):
        if seen is not None:
            seen.append(request)
        return httpx.Response(200, json={"type": "FeatureCollection", "features": features})
    return httpx.Client(transport=httpx.MockTransport(handler))


def feature(ring, **properties):
    return {"type": "Feature", "properties": properties, "geometry": {"type": "Polygon", "coordinates": [ring]}}


def test_seattle_house_is_the_outline_on_its_parcel():
    seen = []
    result = outlines.outlines("seattle", 47.6561, -122.3560, "9906000015",
                               fake([feature(FAR, PIN="9906000015"), feature(SQUARE, PIN="9906000020")], seen))
    assert result["status"] == "ok" and len(result["buildings"]) == 2
    assert [b["house"] for b in result["buildings"]] == [True, False]       # parcel beats position
    assert seen[0].url.host == "services.arcgis.com"


def test_without_a_parcel_match_the_outline_under_the_house_is_used():
    result = outlines.outlines("portland", 47.65612, -122.35600, None,
                               fake([feature(FAR, BLDG_TYPE="House"), feature(SQUARE, BLDG_TYPE="House")]))
    assert [b["house"] for b in result["buildings"]] == [False, True]


def test_garages_are_never_highlighted_and_far_outlines_are_not_guessed():
    result = outlines.outlines("portland", 47.65612, -122.35600, None, fake([feature(SQUARE, BLDG_TYPE="Garage")]))
    assert result["buildings"][0]["house"] is False
    assert "pin" in result["message"]


def test_service_failure_and_unknown_city():
    with pytest.raises(outlines.OutlineError):
        outlines.outlines("seattle", 47.6, -122.3, None,
                          httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    assert outlines.outlines("bellevue", 47.6, -122.2, None)["status"] == "unavailable"


def test_house_height_from_the_county_record():
    assert outlines.house_height_m({"stories": 1.0}) == 4.5
    assert outlines.house_height_m({"stories": 2.0, "height_ft": 20.0}) == 7.1      # measured height wins
    assert outlines.house_height_m({"stories": float("nan")}) is None
    assert outlines.house_height_m(None) is None


def test_point_in_polygon():
    ring = [(lat, lng) for lng, lat in SQUARE]
    assert outlines.contains(ring, 47.65612, -122.35600)
    assert not outlines.contains(ring, 47.65700, -122.35600)


def test_api_endpoint_outside_supported_cities(client):
    body = client.post("/outlines", json={"lat": 40.7128, "lng": -74.0060}).json()
    assert body["status"] == "unavailable" and body["buildings"] == []
    assert client.post("/outlines", json={"lat": 999, "lng": 0}).status_code == 422
