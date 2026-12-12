from core.imagery.base import ExteriorImage
from pipeline.photo_experiments import top_images

HOUSE = (47.6, -122.3)
METERS_PER_DEG_LAT = 111320.0


def photo(image_id, meters_south, compass, pano=False):
    """A photo meters_south of the house, pointing at compass degrees (0 = north, toward the house)."""
    return ExteriorImage(provider="test", image_id=image_id, lat=HOUSE[0] - meters_south / METERS_PER_DEG_LAT,
                         lon=HOUSE[1], compass_angle=compass, captured_at=None, creator=None, license="CC BY-SA 4.0",
                         thumb_url=None, page_url=None, is_pano=pano)


def test_best_photos_first_and_unusable_ones_left_out():
    photos = [photo("far", 30, 0), photo("pano", 5, None, pano=True), photo("near", 10, 0),
              photo("away", 8, 180), photo("middle", 20, 0)]
    assert [p.image_id for p in top_images(photos, *HOUSE)] == ["near", "middle", "far"]


def test_at_most_k_photos():
    photos = [photo("p%d" % i, 5 + i, 0) for i in range(8)]
    assert [p.image_id for p in top_images(photos, *HOUSE, k=3)] == ["p0", "p1", "p2"]
