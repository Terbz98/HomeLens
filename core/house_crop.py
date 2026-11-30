"""House-facing crops. Manual boxes override estimated camera geometry."""
import math
from PIL import Image, ImageOps
import numpy as np


def bearing(lat, lon, target_lat, target_lon):
    a, b = math.radians(lat), math.radians(target_lat)
    d = math.radians(target_lon - lon)
    return math.degrees(math.atan2(math.sin(d) * math.cos(b), math.cos(a)*math.sin(b)-math.sin(a)*math.cos(b)*math.cos(d))) % 360


def signed_offset(heading, target):
    return (target - heading + 180) % 360 - 180


def crop_box(im, box):
    """Normalized left, top, right, bottom; all inside the image."""
    x0, y0, x1, y1 = map(float, box)
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError('invalid normalized box')
    w, h = im.size
    return im.crop((round(x0*w), round(y0*h), round(x1*w), round(y1*h)))


def panorama_view(im, offset, fov=80, size=512):
    """Project a full 2:1 equirectangular panorama to a square perspective.

    offset is clockwise from the panorama center heading. Pitch and roll are assumed zero.
    """
    if not 1.9 <= im.width / im.height <= 2.1:
        raise ValueError('panorama is not a full 2:1 equirectangular image')
    if not 0 < fov < 180 or size < 2 or not math.isfinite(offset):
        raise ValueError('invalid projection parameters')
    a = (np.arange(size) + .5 - size/2) / (size/2) * math.tan(math.radians(fov/2))
    x, y = np.meshgrid(a, -a)
    yaw = np.arctan2(x, 1) + math.radians(offset)
    pitch = np.arctan2(y, np.sqrt(1+x*x))
    src = np.asarray(im.convert('RGB'))
    h, w = src.shape[:2]
    # Bilinear sampling, wrap longitude at the panorama seam.
    u = (yaw/(2*np.pi)+.5)*w-.5
    v = np.clip((.5-pitch/np.pi)*h-.5, 0, h-1)
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    fu, fv = (u-i)[...,None], (v-j)[...,None]
    p = (1-fv)*((1-fu)*src[j,i%w]+fu*src[j,(i+1)%w]) + fv*((1-fu)*src[np.minimum(j+1,h-1),i%w]+fu*src[np.minimum(j+1,h-1),(i+1)%w])
    return Image.fromarray(np.clip(p,0,255).astype(np.uint8))


def house_view(im, offset, pano=False, box=None, source_fov=90, target_fov=65):
    im = ImageOps.exif_transpose(im).convert('RGB')
    if box is not None:
        return crop_box(im, box)
    if offset is None or not math.isfinite(offset):
        raise ValueError('missing signed viewing direction; use a manual crop')
    if pano:
        return panorama_view(im, offset, fov=80)
    # Pinhole projection. Refuse a target outside the assumed field of view.
    if not 0 < target_fov < source_fov < 180:
        raise ValueError('invalid field of view')
    half = source_fov/2
    if abs(offset) >= half:
        raise ValueError('target outside assumed camera field of view')
    # Require a useful minimum portion of the desired view; otherwise skip.
    lo, hi = max(-half,offset-target_fov/2), min(half,offset+target_fov/2)
    if hi-lo < target_fov*.65:
        raise ValueError('target too close to edge')
    norm = lambda a: .5 + .5*math.tan(math.radians(a))/math.tan(math.radians(half))
    return crop_box(im, (max(0,norm(lo)), .08, min(1,norm(hi)), .82))
