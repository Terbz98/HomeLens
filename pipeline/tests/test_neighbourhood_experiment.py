import struct

import shapely

from pipeline.neighbourhood_experiment import gpkg_point, match_school

NAMES = ["Adams Elementary School", "Martin Luther King Jr. Elementary School", "West Seattle Elementary School",
         "West Seattle High School", "Denny International Middle School", "Beacon Hill International School"]


def test_zone_names_match_the_official_school_of_the_right_level():
    assert match_school("Adams", "ES", NAMES) == "Adams Elementary School"
    assert match_school("MLK Jr.", "ES", NAMES) == "Martin Luther King Jr. Elementary School"
    assert match_school("West Seattle Elem", "ES", NAMES) == "West Seattle Elementary School"
    assert match_school("West Seattle HS", "HS", NAMES) == "West Seattle High School"
    assert match_school("Denny Int'l", "MS", NAMES) == "Denny International Middle School"
    assert match_school("Beacon Hill Int'l", "ES", NAMES) == "Beacon Hill International School"
    assert match_school("Nowhere", "ES", NAMES) == ""


def test_geopackage_point_with_and_without_an_envelope():
    wkb = shapely.to_wkb(shapely.Point(-122.3, 47.6))
    plain = b"GP" + bytes([0, 1]) + struct.pack("<i", 4326) + wkb
    with_box = b"GP" + bytes([0, 1 | (1 << 1)]) + struct.pack("<i", 4326) + struct.pack("<4d", -122.3, -122.3, 47.6, 47.6) + wkb
    assert gpkg_point(plain) == (-122.3, 47.6)
    assert gpkg_point(with_box) == (-122.3, 47.6)


def test_geopackage_area_gives_its_centre():
    square = shapely.to_wkb(shapely.box(0.0, 0.0, 2.0, 2.0))
    blob = b"GP" + bytes([0, 1]) + struct.pack("<i", 4326) + square
    assert gpkg_point(blob) == (1.0, 1.0)
