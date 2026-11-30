"""House-specific rent scenario, not a trained individual-rent model."""
import math


def scale_rent(house_price, area_price, area_rent):
    """Return monthly rent from local monthly rent / sale price, or None."""
    try:
        values = tuple(float(x) for x in (house_price, area_price, area_rent))
    except (ValueError, TypeError, OverflowError):
        return None
    if not all(math.isfinite(x) and x > 0 for x in values):
        return None
    house, area, rent = values
    result = house * (rent / area)
    return result if math.isfinite(result) and result > 0 else None
