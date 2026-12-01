"""Portland house-record fields and address matching, shared by the pipeline and the backend."""
import re
from typing import Dict, Optional

import numpy as np
import pandas as pd

CITY = "portland"
ID_PREFIX = "pdx-"

# From the county. A house without these gets no per-house price.
REQUIRED_COLUMNS = ("living_sqft", "lot_sqft", "year_built")
ROOM_COLUMNS = ("bedrooms", "bathrooms")
FOOTPRINT_COLUMNS = ("stories", "height_ft", "footprint_sqft")
# The boosted trees accept missing values, so these may be missing for some houses.
OPTIONAL_COLUMNS = ROOM_COLUMNS + FOOTPRINT_COLUMNS
FEATURE_COLUMNS = REQUIRED_COLUMNS + OPTIONAL_COLUMNS

_DIRECTIONS = {"NORTH": "N", "SOUTH": "S", "EAST": "E", "WEST": "W", "NORTHEAST": "NE", "NORTHWEST": "NW",
               "SOUTHEAST": "SE", "SOUTHWEST": "SW"}
_TYPES = {"STREET": "ST", "AVENUE": "AVE", "AV": "AVE", "BOULEVARD": "BLVD", "DRIVE": "DR", "ROAD": "RD",
          "COURT": "CT", "PLACE": "PL", "LANE": "LN", "TERRACE": "TER", "HIGHWAY": "HWY", "CIRCLE": "CIR",
          "PARKWAY": "PKWY", "ALLEY": "ALY", "SQUARE": "SQ", "TRAIL": "TRL", "LOOP": "LP", "CRESCENT": "CRES"}
_QUADRANTS = {"N", "S", "E", "W", "NE", "NW", "SE", "SW"}
_UNIT = re.compile(r"\b(?:APT|APARTMENT|UNIT|SUITE|STE)\b|#")
_ORDINAL = re.compile(r"^(\d+)(?:ST|ND|RD|TH)$")


def street_key(address: Optional[str]) -> str:
    """'3024 North Kilpatrick Street, Portland, OR' -> '3024 N KILPATRICK ST'. Empty when it names a unit."""
    if not address:
        return ""
    text = str(address).upper()
    if _UNIT.search(text):
        return ""
    words = text.split(",")[0].replace(".", "").split()
    if len(words) < 3 or not words[0].isdigit():
        return ""
    words[0] = str(int(words[0]))
    words[1] = _DIRECTIONS.get(words[1], words[1])
    if words[1] not in _QUADRANTS:  # Portland street names repeat in every quadrant, so it is part of the name
        return ""
    words[-1] = _DIRECTIONS.get(words[-1], _TYPES.get(words[-1], words[-1]))
    return " ".join(words)


def display_address(street: str, zip_code: str) -> str:
    """'1620 SE 157TH AVE' -> '1620 SE 157th Ave, Portland, OR 97233'."""
    out = []
    for word in str(street).upper().split():
        if word in _QUADRANTS:
            out.append(word)
        elif _ORDINAL.match(word):
            out.append(word.lower())
        else:
            out.append(word.title())
    return "%s, Portland, OR %s" % (" ".join(out), zip_code)


def lookup(table: pd.DataFrame, property_id: Optional[str]) -> Optional[Dict]:
    """The facts for one house. Missing optional facts are NaN. None when a required fact is missing."""
    if not property_id or property_id not in table.index:
        return None
    row = table.loc[property_id]
    values = {c: float(row[c]) for c in FEATURE_COLUMNS}
    if not all(np.isfinite(values[c]) and values[c] > 0 for c in REQUIRED_COLUMNS):
        return None
    return values


def describe(record: Dict) -> str:
    """A short plain-English summary of the facts the model used, skipping unknown ones."""
    parts = ["{:,.0f} sq ft living area".format(record["living_sqft"]), "built %d" % record["year_built"]]
    if np.isfinite(record["bedrooms"]):
        parts.append("%d bedroom%s" % (record["bedrooms"], "" if record["bedrooms"] == 1 else "s"))
    if np.isfinite(record["bathrooms"]):
        parts.append("%g bathroom%s" % (record["bathrooms"], "" if record["bathrooms"] == 1 else "s"))
    if np.isfinite(record["stories"]):
        parts.append("%d stor%s" % (record["stories"], "y" if record["stories"] == 1 else "ies"))
    parts.append("{:,.0f} sq ft lot".format(record["lot_sqft"]))
    return ", ".join(parts)
